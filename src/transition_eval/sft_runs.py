import json
from pathlib import Path
from shutil import copyfile

from training.data_archive import digest_file
from transition_eval.endpoint import JsonlWriter, read_jsonl
from transition_eval.evaluation import CONTROLS
from transition_eval.stages import BELIEFS_FILE, JUDGMENTS_FILE, PREDICTIONS_FILE

ARM_NAMES = ("t1", "t2", "t2-4096")
STRUCTURED_MODE = "structured"
STAGE_FILES = {"predict": PREDICTIONS_FILE, "judge": JUDGMENTS_FILE}


def merge_structured_beliefs(base_beliefs: Path, structured_beliefs: Path, output: Path) -> int:
    """Write a belief cache whose structured records come from a second replay.

    The records of the other tracker modes are kept from the base cache as raw lines, so no
    record is re-serialized.

    Args:
        base_beliefs: Belief cache of the base replay.
        structured_beliefs: Belief cache holding only `structured` records.
        output: New belief cache.

    Returns:
        Number of records written.
    """
    replacements = structured_beliefs.read_bytes().splitlines(keepends=True)
    if {json.loads(line)["mode"] for line in replacements} != {STRUCTURED_MODE}:
        raise ValueError(f"{structured_beliefs} must hold only structured belief records.")
    kept = [
        line
        for line in base_beliefs.read_bytes().splitlines(keepends=True)
        if json.loads(line)["mode"] != STRUCTURED_MODE
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"".join([*kept, *replacements]))
    return len(kept) + len(replacements)


def read_control_judgments(base_run_dir: Path) -> list[dict]:
    """Read the label-control judgments of a finished run.

    Args:
        base_run_dir: Run directory holding `judgments.jsonl`.

    Returns:
        The `label_self` and `label_other` judgment records.
    """
    return [
        record
        for record in read_jsonl(base_run_dir / JUDGMENTS_FILE)
        if record["condition"] in CONTROLS
    ]


def prepare_run_dir(run_dir: Path, beliefs: Path, controls: list[dict]) -> dict[str, int]:
    """Prepare one arm's run directory with its belief cache and the copied control judgments.

    The belief cache is copied once and never replaced, because the recorded predictions depend
    on it; a different cache already in the directory is an error. Controls already recorded
    are not written again, so the call is safe to repeat after a disconnect.

    Args:
        run_dir: Run directory of the arm, created when missing.
        beliefs: Belief cache the arm's predictions read.
        controls: Control judgments copied from the base run.

    Returns:
        Number of belief records in the cache and of control judgments added.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / BELIEFS_FILE
    if not target.exists():
        copyfile(beliefs, target)
    elif digest_file(target) != digest_file(beliefs):
        raise FileExistsError(f"{target} differs from the belief cache of this run.")
    judgments = run_dir / JUDGMENTS_FILE
    repair_jsonl(judgments)
    recorded = {(record["condition"], record["sample_id"]) for record in read_jsonl(judgments)}
    writer = JsonlWriter(judgments)
    added = [
        record for record in controls if (record["condition"], record["sample_id"]) not in recorded
    ]
    for record in added:
        writer.append(record)
    return {"belief_records": len(read_jsonl(target)), "controls_added": len(added)}


def repair_jsonl(path: Path) -> int:
    """Drop a torn final record that an interrupted append may have left.

    Args:
        path: JSON Lines file, which may not exist.

    Returns:
        Number of trailing lines removed.
    """
    if not path.exists():
        return 0
    lines = path.read_bytes().splitlines(keepends=True)
    kept = len(lines)
    while kept and not is_complete_record(lines[kept - 1]):
        kept -= 1
    if kept < len(lines):
        path.write_bytes(b"".join(lines[:kept]))
    return len(lines) - kept


def is_complete_record(line: bytes) -> bool:
    """Tell whether a line is a newline-terminated JSON value.

    Args:
        line: Raw line including its terminator.

    Returns:
        True when the line ends with a newline and parses as JSON.
    """
    if not line.endswith(b"\n"):
        return False
    try:
        json.loads(line)
    except json.JSONDecodeError:
        return False
    return True


def find_incomplete_stage(run_dir: Path, stage: str, expected: int) -> str | None:
    """Compare the records of a finished stage with the number it must hold.

    Args:
        run_dir: Run directory of one arm.
        stage: `predict` or `judge`.
        expected: Required number of distinct `(condition, sample_id)` records.

    Returns:
        A description of the mismatch, or None when the stage holds exactly the expected set.
    """
    records = read_jsonl(run_dir / STAGE_FILES[stage])
    distinct = {(record["condition"], record["sample_id"]) for record in records}
    if len(records) == expected and len(distinct) == expected:
        return None
    return (
        f"{run_dir / STAGE_FILES[stage]} holds {len(records)} records "
        f"({len(distinct)} distinct), expected {expected}."
    )


def find_summary_differences(
    reference: object, candidate: object, tolerance: float = 1e-9, path: str = ""
) -> list[str]:
    """List the values of two nested summaries that differ.

    Args:
        reference: Summary read from the reference run.
        candidate: Summary to compare.
        tolerance: Largest accepted absolute difference between two numbers.
        path: Location of the compared values, extended while recursing.

    Returns:
        One description per differing value, empty when the summaries agree.
    """
    if isinstance(reference, dict) and isinstance(candidate, dict):
        keys = sorted(reference.keys() | candidate.keys())
        return [
            difference
            for key in keys
            for difference in find_summary_differences(
                reference.get(key), candidate.get(key), tolerance, f"{path}/{key}"
            )
        ]
    if isinstance(reference, list) and isinstance(candidate, list):
        if len(reference) != len(candidate):
            return [f"{path}: {len(reference)} entries against {len(candidate)}"]
        return [
            difference
            for index, (left, right) in enumerate(zip(reference, candidate, strict=True))
            for difference in find_summary_differences(left, right, tolerance, f"{path}[{index}]")
        ]
    if (
        isinstance(reference, int | float)
        and isinstance(candidate, int | float)
        and not isinstance(reference, bool)
        and not isinstance(candidate, bool)
    ):
        is_close = abs(reference - candidate) <= tolerance
        return [] if is_close else [f"{path}: {reference!r} against {candidate!r}"]
    return [] if reference == candidate else [f"{path}: {reference!r} against {candidate!r}"]
