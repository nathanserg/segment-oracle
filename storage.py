"""Saved segments and settings, in data/segments.json.

Strava only allows its data to be cached for 7 days. For Strava segments, only
the ID, your tags and the crown time you typed are saved. The rest is fetched
again when needed. Segments typed in by hand are saved in full.
"""

import json
import uuid
from pathlib import Path

from predictor import DEFAULT_CONDITIONS

DATA_FILE = Path(__file__).parent / "data" / "segments.json"


def load():
    data = {"references": [], "targets": [], "conditions": {}}
    if DATA_FILE.exists():
        data.update(json.loads(DATA_FILE.read_text(encoding="utf-8")))
    data["conditions"] = {**DEFAULT_CONDITIONS, **data["conditions"]}
    return data


def save(data):
    DATA_FILE.parent.mkdir(exist_ok=True)
    temporary = DATA_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(DATA_FILE)


def new_entry(segment_id=None, manual=None, trail=False, wet=False, technical=False, **extra):
    return {
        "key": uuid.uuid4().hex,
        "segment_id": segment_id,
        "manual": manual,
        "trail": trail,
        "wet": wet,
        "technical": technical,
        **extra,
    }
