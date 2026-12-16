"""Selection-only score hooks for the controlled overnight experiment."""
import hashlib

DECISIONS = None


def selected(document, record):
    if DECISIONS is None:
        raise RuntimeError('Use runs/overnight_prepare.py to verify and load score decisions')
    key=hashlib.sha256(document.encode('utf-8')).digest()
    if key not in DECISIONS:
        raise KeyError(f'Missing scored document: {key.hex()}')
    return DECISIONS[key]
