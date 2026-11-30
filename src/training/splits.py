import hashlib

import polars as pl

from training.config import SplitFractions

SPLIT_NAMES = ("train", "validation", "test")


def split_position(trajectory_id: str, seed: int) -> float:
    """Map a trajectory to a reproducible position in the unit interval.

    Args:
        trajectory_id: Trajectory identifier.
        seed: Salt that selects an independent assignment.

    Returns:
        Position in [0, 1) derived from the SHA-256 digest of the seed and identifier.
    """
    digest = hashlib.sha256(f"{seed}:{trajectory_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_trajectory_splits(
    trajectory_ids: list[str], fractions: SplitFractions, seed: int
) -> pl.DataFrame:
    """Assign whole trajectories to train, validation, and test splits.

    Every transition of a trajectory shares its split, so nearly identical consecutive
    screenshots never cross partitions. Assignment depends only on the seed and the
    identifier, so adding trajectories or replacing labels leaves existing assignments
    unchanged. Split sizes follow the fractions only approximately on small datasets.

    Args:
        trajectory_ids: Trajectory identifiers, possibly repeated.
        fractions: Target shares of trajectories per split.
        seed: Salt of the assignment hash.

    Returns:
        Frame with one row per distinct trajectory, sorted by `trajectory_id`, and its `split`.
    """
    validation_start = fractions.train
    test_start = fractions.train + fractions.validation
    identifiers = sorted(set(trajectory_ids))
    splits = []
    for trajectory_id in identifiers:
        position = split_position(trajectory_id, seed)
        if position < validation_start:
            splits.append("train")
        elif position < test_start:
            splits.append("validation")
        else:
            splits.append("test")
    return pl.DataFrame(
        {"trajectory_id": identifiers, "split": splits},
        schema={"trajectory_id": pl.String(), "split": pl.String()},
    )


def order_deterministically(samples: pl.DataFrame, seed: int, limit: int | None) -> pl.DataFrame:
    """Order samples by a seeded hash of their identifiers and keep the first ones.

    Args:
        samples: Selected manifest records.
        seed: Salt of the ordering hash.
        limit: Number of samples kept, or all when None.

    Returns:
        Reproducible subset spread across trajectories.
    """
    positions = [split_position(sample_id, seed) for sample_id in samples["sample_id"]]
    ordered = samples.with_columns(pl.Series("position", positions)).sort("position")
    return ordered.drop("position").head(limit if limit is not None else ordered.height)
