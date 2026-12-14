"""Use previously verified FineWeb scores through the official selection hook."""
import hashlib


_fineweb_decisions = None


def set_fineweb_decisions(decisions):
    global _fineweb_decisions
    _fineweb_decisions = decisions


def fineweb_edu(document, _record):
    if _fineweb_decisions is None:
        raise ValueError("Prepare FineWeb-Edu with scripts.prepare_filtered_pretraining")
    key = hashlib.sha256(document.encode("utf-8")).digest()
    try:
        return _fineweb_decisions[key]
    except KeyError:
        raise ValueError(f"No archived FineWeb score for document {key.hex()}") from None
