import hashlib
import json
from pathlib import Path


def fingerprint_values(values: dict) -> str:
    """Fingerprint JSON-compatible values independently of key order.

    Args:
        values: Values that determine a cached computation.

    Returns:
        SHA-256 digest of the canonical JSON encoding.
    """
    encoded = json.dumps(values, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def transition_cache_key(encoder_fingerprint: str, record: dict, instruction: str) -> str:
    """Key the frozen encodings of one transition by everything that determines them.

    The key covers the encoder fingerprint (model revision, package versions, geometry, and
    templates), the rendered editing instruction, which contains the transition label, and
    the content digests of both screenshots. Changing any of them yields a new key, so stale
    entries are never read.

    Args:
        encoder_fingerprint: Fingerprint of the frozen encoders and preprocessing.
        record: Manifest record with `current_sha256` and `next_sha256`.
        instruction: Rendered image-editing instruction.

    Returns:
        Hexadecimal cache key.
    """
    return fingerprint_values(
        {
            "encoder": encoder_fingerprint,
            "instruction": instruction,
            "current_sha256": record["current_sha256"],
            "next_sha256": record["next_sha256"],
        }
    )


def cache_entry_path(directory: Path, key: str) -> Path:
    """Locate the cache file of a key, sharded by its first two characters.

    Args:
        directory: Cache root.
        key: Cache key from transition_cache_key.

    Returns:
        Path of the safetensors entry.
    """
    return directory / key[:2] / f"{key}.safetensors"
