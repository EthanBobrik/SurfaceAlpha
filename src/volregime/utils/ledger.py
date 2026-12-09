"""
The record of every variant tried.

A result means less when it is the best of many attempts, so every attempt is
written down, kept or not, and the report states how many there were. The ledger is
a JSON list that only grows.
"""

import json
import os
from datetime import datetime
from pathlib import Path


def read(path) -> list[dict]:
    """Every entry, oldest first. A ledger that does not exist yet is empty."""
    path = Path(path)
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"The ledger at {path} cannot be read ({error}); it was left as it is.") from error
    if not isinstance(entries, list):
        raise ValueError(f"The ledger at {path} is not a list; it was left as it is.")
    return entries


def record(path, entry: dict, now: str | None = None) -> dict:
    """
    Append `entry` with the time it was made and return it as stored.

    An entry needs a `name` (the variant) and a `what` (one line on what was tried);
    any other fields (hypothesis, numbers, verdict, note) are kept as given.
    """
    if not entry.get("name") or not entry.get("what"):
        raise ValueError("A ledger entry needs a name and a what: the variant, and one line on what was tried.")
    path = Path(path)
    entries = read(path)
    stored = {"at": now or datetime.now().isoformat(timespec="seconds"), **entry}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside it, then swapped in, so a failed write never empties the ledger.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(entries + [stored], indent=2) + "\n")
    os.replace(temporary, path)
    return stored
