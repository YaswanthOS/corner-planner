"""Load the SkillCorner A-League 2024/25 open data straight from GitHub into memory.

Nothing is written to disk. The data version is fixed (``REV``), so a later update of the open data cannot change the
results. For development you can point ``CORNERPLAN_DATA_DIR`` at a local copy of
``SkillCorner/opendata/data`` (with the tracking files fetched from Git LFS) to skip the downloads.
"""
from __future__ import annotations

import http.client
import io
import json
import os
import time
import urllib.request
from functools import lru_cache

import pandas as pd

REV = "4340d274572876239c154c90bc507a9b3250a656"   # SkillCorner/opendata, 14 September 2026
RAW = f"https://raw.githubusercontent.com/SkillCorner/opendata/{REV}/data"
MEDIA = f"https://media.githubusercontent.com/media/SkillCorner/opendata/{REV}/data"  # tracking files live in Git LFS


def _read(rel: str, lfs: bool = False) -> bytes:
    local = os.environ.get("CORNERPLAN_DATA_DIR")
    if local:
        with open(os.path.join(local, rel), "rb") as fh:
            return fh.read()
    for attempt in range(4):                          # 90 MB files: a dropped connection should not end the run
        try:
            with urllib.request.urlopen(f"{MEDIA if lfs else RAW}/{rel}", timeout=300) as resp:
                return resp.read()
        except (OSError, http.client.HTTPException):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def match_ids() -> list[int]:
    return [m["id"] for m in json.loads(_read("matches.json"))]


def load_meta(mid: int) -> dict:
    return json.loads(_read(f"matches/{mid}/{mid}_match.json"))


def load_events(mid: int) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(_read(f"matches/{mid}/{mid}_dynamic_events.csv")), low_memory=False)


def load_phases(mid: int) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(_read(f"matches/{mid}/{mid}_phases_of_play.csv")))


@lru_cache(maxsize=1)   # keep the last match's tracking so several passes over one match download it once
def _tracking_bytes(mid: int) -> bytes:
    return _read(f"matches/{mid}/{mid}_tracking_extrapolated.jsonl", lfs=True)


def load_tracking(mid: int, frames: set[int] | None = None) -> dict[int, dict]:
    """Tracking frames (10 fps) as {frame: record}. Pass ``frames`` to parse only the frames you need."""
    out = {}
    for line in _tracking_bytes(mid).splitlines():
        if not line:
            continue
        if frames is not None:
            f = int(line[10:line.index(b",")])  # lines start with {"frame": N,
            if f not in frames:
                continue
        rec = json.loads(line)
        out[rec["frame"]] = rec
    return out
