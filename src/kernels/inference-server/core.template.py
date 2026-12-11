import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)

KERNEL_SETTINGS: str = "{}"
SERVE_SCRIPT: str = ""
SERVE_SCRIPT_PATH = Path("serve.py")


def load_kernel_settings() -> dict:
    """Load the settings embedded by `scripts/host_inference_server.py`.

    Returns:
        Mapping with the Tailscale `hostname` and `tailscale_auth_key`, the `vllm_version` to
        install, and the `server_environment` mapping read by `serve.py`.
    """
    settings = json.loads(KERNEL_SETTINGS)
    if not settings or not SERVE_SCRIPT:
        raise RuntimeError(
            "Embedded settings are empty. Run through host_inference_server.py to embed them."
        )
    return settings


def install_vllm(vllm_version: str) -> None:
    """Install vLLM, vLLM-Omni, and the server runtime dependency with pip.

    Args:
        vllm_version: Version shared by the `vllm` and `vllm-omni` packages.
    """
    logging.getLogger("install").info("Installing vllm and vllm-omni %s...", vllm_version)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            f"vllm=={vllm_version}",
            f"vllm-omni=={vllm_version}",
            "python-decouple==3.8",
        ],
        check=True,
    )


class TailscaleManager:
    """Manages the Tailscale daemon lifecycle including installation, login, and automatic restart.

    Attributes:
        hostname: The Tailscale hostname to advertise.
        auth_key: The Tailscale auth key used for login.
        socks5_port: The local SOCKS5 proxy port exposed by the daemon.

    Args:
        hostname: The Tailscale hostname to advertise.
        auth_key: The Tailscale auth key used for login.
        socks5_port: The local SOCKS5 proxy port for the daemon to listen on.
    """

    hostname: str
    auth_key: str
    socks5_port: int

    def __init__(self, hostname: str, auth_key: str, socks5_port: int = 1055) -> None:
        self.hostname = hostname
        self.auth_key = auth_key
        self.socks5_port = socks5_port
        self._log = logging.getLogger("TailscaleManager")
        self._stop_event = threading.Event()
        self._daemon_process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def install(self) -> None:
        """Install Tailscale via the official install script."""
        self._log.info("Installing Tailscale...")
        subprocess.run(
            "curl -fsSL https://tailscale.com/install.sh | sh",
            shell=True,
            check=True,
        )
        self._log.info("Tailscale installed successfully.")

    def _start_daemon(self) -> subprocess.Popen:
        self._log.info(
            "Starting tailscaled (userspace networking, SOCKS5 :%d)...", self.socks5_port
        )
        process = subprocess.Popen(
            [
                "tailscaled",
                "-tun=userspace-networking",
                f"--socks5-server=localhost:{self.socks5_port}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self._log.info("tailscaled started (pid=%d).", process.pid)
        return process

    def _login(self) -> None:
        self._log.info("Logging into Tailscale as '%s'...", self.hostname)
        subprocess.run(
            [
                "tailscale",
                "up",
                f"--hostname={self.hostname}",
                f"--auth-key={self.auth_key}",
            ],
            check=True,
        )
        self._log.info("Tailscale login successful.")

    def _stream_daemon_logs(self, process: subprocess.Popen) -> None:
        if process.stdout is None:
            return
        for line in process.stdout:
            self._log.info("[tailscaled] %s", line.decode(errors="replace").rstrip())

    def _run(self) -> None:
        self._daemon_process = self._start_daemon()
        time.sleep(2)
        self._login()

        log_thread = threading.Thread(
            target=self._stream_daemon_logs,
            args=(self._daemon_process,),
            daemon=True,
        )
        log_thread.start()

        while not self._stop_event.is_set():
            return_code = self._daemon_process.poll()
            if return_code is not None:
                self._log.warning("tailscaled exited with code %d, restarting...", return_code)
                self._daemon_process = self._start_daemon()
                log_thread = threading.Thread(
                    target=self._stream_daemon_logs,
                    args=(self._daemon_process,),
                    daemon=True,
                )
                log_thread.start()
            self._stop_event.wait(timeout=5)

        self._log.info(
            "Stop requested, terminating tailscaled (pid=%d)...", self._daemon_process.pid
        )
        self._daemon_process.terminate()
        try:
            self._daemon_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._log.warning("tailscaled did not exit cleanly, killing it.")
            self._daemon_process.kill()
        self._log.info("tailscaled stopped.")

    def start(self) -> None:
        """Start the Tailscale management thread (non-blocking)."""
        self._thread = threading.Thread(target=self._run, name="TailscaleManager", daemon=True)
        self._thread.start()
        self._log.info("TailscaleManager thread started.")

    def stop(self) -> None:
        """Signal the management thread to stop and wait for it to finish."""
        self._log.info("Stopping TailscaleManager...")
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        self._log.info("TailscaleManager stopped.")

    def is_alive(self) -> bool:
        """Return whether the management thread is still running."""
        return self._thread is not None and self._thread.is_alive()


def main() -> None:
    """Install the servers, join the tailnet, and run `serve.py` until it exits."""
    log = logging.getLogger("main")
    settings = load_kernel_settings()
    tailscale = TailscaleManager(
        hostname=settings["hostname"], auth_key=settings["tailscale_auth_key"]
    )
    tailscale.install()
    install_vllm(settings["vllm_version"])
    SERVE_SCRIPT_PATH.write_text(SERVE_SCRIPT)

    tailscale.start()
    try:
        result = subprocess.run(
            [sys.executable, str(SERVE_SCRIPT_PATH)],
            env={**os.environ, **settings["server_environment"]},
        )
        log.error("serve.py exited with code %d.", result.returncode)
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt received, shutting down...")
    finally:
        tailscale.stop()
        log.info("Shutdown complete.")


if __name__ == "__main__":
    main()
