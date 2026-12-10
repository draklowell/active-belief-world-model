import argparse
import csv
import json
import logging
import sys
import threading
import time
from contextlib import suppress
from multiprocessing import get_context
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event
from pathlib import Path

import psutil
from desktop_env.desktop_env import DesktopEnv

logger = logging.getLogger("measure_environment_memory")

GIB = 1024**3


def load_task(domain: str, index: int) -> dict:
    """Load one task of a domain from the small manifest.

    Args:
        domain: OSWorld domain in `evaluation_examples/small.json`.
        index: Position of the task within the domain.

    Returns:
        The task configuration.
    """
    manifest = json.loads(Path("evaluation_examples/small.json").read_text(encoding="utf-8"))
    task_id = manifest[domain][index]
    path = Path("evaluation_examples/examples") / domain / f"{task_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def run_environment(
    worker_index: int,
    first_task: dict,
    second_task: dict,
    ready_queue: Queue,
    start_event: Event,
) -> None:
    """Reset an environment on two tasks while the main process samples memory.

    Args:
        worker_index: Position of this environment in start order.
        first_task: Task loaded before the environments run together.
        second_task: Task loaded afterwards, which restarts the VM.
        ready_queue: Queue that receives a message after each reset.
        start_event: Event set once every environment has loaded its first task.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    env = DesktopEnv(
        provider_name="docker",
        snapshot_name="init_state",
        action_space="pyautogui",
        headless=True,
        require_a11y_tree=False,
    )
    try:
        env.reset(task_config=first_task)
        ready_queue.put((worker_index, "first_reset_done"))
        start_event.wait()
        for _ in range(12):
            env.controller.get_screenshot()
            time.sleep(5)
        env.reset(task_config=second_task)
        ready_queue.put((worker_index, "second_reset_done"))
        for _ in range(12):
            env.controller.get_screenshot()
            time.sleep(5)
    finally:
        env.close()


def sample_memory(rows: list[dict], phase: list[str], stop_event: threading.Event) -> None:
    """Append one memory sample every two seconds until stopped.

    Args:
        rows: Samples with phase, used, available, swap, QEMU, and Python memory in GiB.
        phase: One-element list holding the current phase label.
        stop_event: Event that ends sampling.
    """
    while not stop_event.is_set():
        memory = psutil.virtual_memory()
        swap = psutil.swap_memory()
        qemu_rss = 0
        for process in psutil.process_iter(["name", "memory_info"]):
            if process.info["memory_info"] and "qemu" in (process.info["name"] or ""):
                qemu_rss += process.info["memory_info"].rss
        python_processes = [psutil.Process(), *psutil.Process().children(recursive=True)]
        python_rss = 0
        for process in python_processes:
            with suppress(psutil.NoSuchProcess):
                python_rss += process.memory_info().rss
        rows.append(
            {
                "time": time.strftime("%H:%M:%S"),
                "phase": phase[0],
                "used_gib": round((memory.total - memory.available) / GIB, 2),
                "available_gib": round(memory.available / GIB, 2),
                "swap_used_gib": round(swap.used / GIB, 2),
                "qemu_rss_gib": round(qemu_rss / GIB, 2),
                "python_rss_gib": round(python_rss / GIB, 2),
            }
        )
        time.sleep(2)


def main() -> None:
    """Start environments one by one while memory allows and record memory over time."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-envs", type=int, default=4)
    parser.add_argument("--min-available-gib", type=float, default=4.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    task_pairs = [
        (load_task("multi_apps", 0), load_task("libreoffice_calc", 0)),
        (load_task("libreoffice_impress", 0), load_task("vs_code", 0)),
        (load_task("gimp", 0), load_task("thunderbird", 0)),
        (load_task("chrome", 0), load_task("vlc", 0)),
    ]

    rows: list[dict] = []
    phase = ["idle_baseline"]
    stop_event = threading.Event()
    sampler = threading.Thread(target=sample_memory, args=(rows, phase, stop_event))
    sampler.start()
    time.sleep(10)

    context = get_context("spawn")
    ready_queue = context.Queue()
    start_event = context.Event()
    workers = []
    try:
        for worker_index in range(args.max_envs):
            available = psutil.virtual_memory().available / GIB
            if available < args.min_available_gib:
                logger.warning(
                    "Not starting environment %d: %.1f GiB available", worker_index + 1, available
                )
                break
            phase[0] = f"starting_env_{worker_index + 1}"
            logger.info("Starting environment %d (%.1f GiB available)", worker_index + 1, available)
            first_task, second_task = task_pairs[worker_index]
            worker = context.Process(
                target=run_environment,
                args=(worker_index, first_task, second_task, ready_queue, start_event),
            )
            worker.start()
            workers.append(worker)
            logger.info("Environment %s", ready_queue.get(timeout=900))
            phase[0] = f"{worker_index + 1}_envs_loaded"
            time.sleep(20)

        phase[0] = f"{len(workers)}_envs_running_and_resetting"
        start_event.set()
        for _ in workers:
            logger.info("Environment %s", ready_queue.get(timeout=900))
        for worker in workers:
            worker.join(timeout=900)
        phase[0] = "after_close"
        time.sleep(10)
    finally:
        start_event.set()
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        stop_event.set()
        sampler.join()
        with args.output.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Wrote %d samples to %s", len(rows), args.output)


if __name__ == "__main__":
    main()
