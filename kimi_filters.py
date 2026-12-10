"""Selection-only lookup for scores produced by the local Kimi judge."""
import hashlib
import json
import os
import sqlite3

_connection = None
_partitions = {}


def keep(document, record):
    global _connection
    if _connection is None:
        path = os.environ["KIMI_SELECTION_DATABASE"]
        _connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    digest = hashlib.sha256(document.encode()).hexdigest()
    row = _connection.execute("SELECT result FROM scores WHERE hash=?", (digest,)).fetchone()
    if row is None:
        raise ValueError(f"Unscored FineWeb document: {digest}; complete scoring before building the source")
    return bool(json.loads(row[0])["decision"]["keep"])


def keep_prefiltered(document, record):
    """Apply exactly the scoring prefilter, then require a saved Kimi decision."""
    from my_filters import (length_min_tokens_704, length_max_tokens_2048,
                            language_score_093, alphabetic_fraction_090, repetition_max_008)
    if not (length_min_tokens_704(document, record) and length_max_tokens_2048(document, record)
            and language_score_093(document, record) and alphabetic_fraction_090(document, record)
            and repetition_max_008(document, record)):
        return False
    digest = hashlib.sha256(document.encode()).hexdigest()
    index = int(digest[:16], 16) % 6
    if index not in _partitions:
        base = os.environ["NANOCHAT_BASE_DIR"]
        path = f"{base}/selection/kimi-704-2048-part-{index}.sqlite"
        _partitions[index] = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    row = _partitions[index].execute("SELECT result FROM scores WHERE hash=?", (digest,)).fetchone()
    if row is None:
        raise ValueError(f"Missing Kimi score for eligible document {digest}")
    return bool(json.loads(row[0])["decision"]["keep"])


def _cached_decision(document):
    digest = hashlib.sha256(document.encode()).hexdigest()
    index = int(digest[:16], 16) % 6
    if index not in _partitions:
        base = os.environ["NANOCHAT_BASE_DIR"]
        path = f"{base}/selection/kimi-704-2048-part-{index}.sqlite"
        _partitions[index] = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    row = _partitions[index].execute("SELECT result FROM scores WHERE hash=?", (digest,)).fetchone()
    return json.loads(row[0])["decision"] if row else None


def keep_unscored_or_accepted(document, record):
    """Keep unjudged raw documents and judged documents accepted by the original rule."""
    decision = _cached_decision(document)
    return decision is None or (decision["quality"] >= 2 and decision["relevance"] >= 1)


def keep_scored_quality_2(document, record):
    """Keep only scored documents with quality >=2, regardless of relevance."""
    decision = _cached_decision(document)
    return decision is not None and decision["quality"] >= 2
