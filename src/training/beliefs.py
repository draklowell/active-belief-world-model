import hashlib
from pathlib import Path

import polars as pl

from training.config import BeliefSettings
from training.splits import split_position

BELIEF_EXPORT_SCHEMA = {
    "sample_id": pl.String,
    "split": pl.String,
    "mode": pl.String,
    "step_id": pl.Int64,
    "position": pl.Int64,
    "belief": pl.String,
    "is_parsed": pl.Boolean,
    "num_claims": pl.Int64,
}
REQUIRED_BELIEF_FIELDS = ("sample_id", "split", "mode", "belief", "is_parsed")
DROPOUT_SALT = "belief_dropout"


def fingerprint_file(path: Path) -> str:
    """Compute the SHA-256 digest of a file's bytes.

    Args:
        path: File to digest.

    Returns:
        Hexadecimal SHA-256 digest.
    """
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_belief_export(settings: BeliefSettings) -> pl.DataFrame:
    """Read the belief records of the configured tracker mode, one per sample.

    Records with a missing required field, or several records of one sample, fail with a
    ValueError.

    Args:
        settings: Belief export path and tracker mode.

    Returns:
        One row per sample with the export fields, among them the rendered `belief` and
        `is_parsed`.
    """
    records = pl.read_ndjson(settings.export_path, schema=BELIEF_EXPORT_SCHEMA).filter(
        pl.col("mode") == settings.mode
    )
    incomplete = records.filter(pl.any_horizontal(pl.col(REQUIRED_BELIEF_FIELDS).is_null()))
    if not incomplete.is_empty():
        raise ValueError(
            f"{incomplete.height} belief records in {settings.export_path} lack one of "
            f"{REQUIRED_BELIEF_FIELDS}."
        )
    duplicated = records.filter(pl.col("sample_id").is_duplicated())["sample_id"].unique().sort()
    if not duplicated.is_empty():
        raise ValueError(
            f"The belief export has several {settings.mode} records for samples: "
            f"{', '.join(duplicated)}."
        )
    return records


def attach_beliefs(samples: pl.DataFrame, beliefs: pl.DataFrame) -> pl.DataFrame:
    """Join selected samples to their beliefs b_t on `sample_id`, keeping the sample order.

    A selected sample without a belief record, or with a record of another split, fails with a
    ValueError naming the samples.

    Args:
        samples: Selected manifest records with their `split`.
        beliefs: Belief records from load_belief_export.

    Returns:
        Samples with the rendered `belief` and its `belief_is_parsed` flag.
    """
    missing = samples.join(beliefs, on="sample_id", how="anti")["sample_id"].sort()
    if not missing.is_empty():
        raise ValueError(
            f"The belief export has no record for {missing.len()} selected samples: "
            f"{', '.join(missing)}."
        )
    joined = samples.join(
        beliefs.select(
            "sample_id",
            pl.col("split").alias("belief_split"),
            "belief",
            pl.col("is_parsed").alias("belief_is_parsed"),
        ),
        on="sample_id",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    mismatched = joined.filter(pl.col("belief_split") != pl.col("split"))["sample_id"].sort()
    if not mismatched.is_empty():
        raise ValueError(
            f"Belief records of {mismatched.len()} selected samples belong to another split: "
            f"{', '.join(mismatched)}."
        )
    return joined.drop("belief_split")


def omit_beliefs(samples: pl.DataFrame, probability: float, seed: int) -> pl.DataFrame:
    """Omit b_t from a deterministic share of samples for belief dropout.

    Each sample is omitted when a seeded hash of its identifier falls below the probability,
    so the choice is fixed across epochs, resumptions, and selections.

    Args:
        samples: Samples with attached beliefs.
        probability: Probability that a sample omits b_t.
        seed: Salt of the hash.

    Returns:
        Samples with `is_belief_omitted` and a null `belief` where b_t is omitted.
    """
    is_omitted = [
        split_position(f"{DROPOUT_SALT}:{sample_id}", seed) < probability
        for sample_id in samples["sample_id"]
    ]
    return samples.with_columns(
        pl.Series("is_belief_omitted", is_omitted, dtype=pl.Boolean)
    ).with_columns(
        pl.when(pl.col("is_belief_omitted"))
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.col("belief"))
        .alias("belief")
    )


def count_belief_states(samples: pl.DataFrame) -> dict[str, int]:
    """Count the attached beliefs that are empty or come from an unparsed tracker update.

    Args:
        samples: Samples with attached beliefs, before belief dropout.

    Returns:
        Number of `samples`, of `empty_beliefs`, and of `unparsed_beliefs`.
    """
    return {
        "samples": samples.height,
        "empty_beliefs": samples.filter(pl.col("belief") == "").height,
        "unparsed_beliefs": samples.filter(~pl.col("belief_is_parsed")).height,
    }


def condition_on_beliefs(
    settings: BeliefSettings, train: pl.DataFrame, validation: pl.DataFrame, seed: int
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Attach beliefs to the selected samples and apply belief dropout to the training samples.

    Args:
        settings: Belief export, tracker mode, and dropout probability.
        train: Selected training samples.
        validation: Selected validation samples.
        seed: Salt of the belief dropout hash.

    Returns:
        Training samples whose b_t is omitted by dropout, validation samples that all keep
        b_t, and metadata with the export path, its SHA-256, the mode, the dropout
        probability, and for `train` and `validation` the counts of count_belief_states, plus
        the number and fraction of training samples that omit b_t.
    """
    beliefs = load_belief_export(settings)
    train = attach_beliefs(train, beliefs)
    validation = attach_beliefs(validation, beliefs)
    train_states = count_belief_states(train)
    train = omit_beliefs(train, settings.dropout, seed)
    omitted = train.filter(pl.col("is_belief_omitted")).height
    metadata = {
        "export_path": str(settings.export_path),
        "export_sha256": fingerprint_file(settings.export_path),
        "mode": settings.mode,
        "dropout": settings.dropout,
        "train": train_states
        | {
            "omitted_beliefs": omitted,
            "omitted_fraction": omitted / train.height if train.height else 0.0,
        },
        "validation": count_belief_states(validation),
    }
    return train, validation, metadata
