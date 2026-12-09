"""Selection-only lookup for scores produced by the local Kimi judge."""
import hashlib
import json
import os
import sqlite3

_connection = None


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
