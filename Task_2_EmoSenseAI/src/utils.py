"""Small reusable project utilities."""

from __future__ import annotations

import json
from pathlib import Path


def read_json(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def format_actor_ids(actor_ids: list[int] | tuple[int, ...] | set[int]) -> str:
    return ", ".join(str(actor_id) for actor_id in sorted(actor_ids))
