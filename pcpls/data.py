"""Official SkillCorner open-data download and tracking loader (pinned commit)."""

import json
import os
import time

import orjson
import requests

from pcpls.config import CFG

_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = "pcpls-analytics-cup"


def _fetch(url: str, dest: str, attempts: int = 4) -> str:
    """Download url -> dest once; later runs read the cached copy."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for k in range(attempts):
        try:
            with _SESSION.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception:
            if k == attempts - 1:
                raise
            time.sleep(2 ** k)
    return dest


def match_file(match_id: int, kind: str, dirs: dict, cfg: dict = CFG) -> str:
    """Fetch match file: kind in {'match.json', 'dynamic_events.csv', 'tracking_extrapolated.jsonl'}."""
    name = f"{match_id}_{kind}"
    base = cfg["media_url"] if kind.endswith(".jsonl") else cfg["raw_url"]
    dest = os.path.join(dirs["data"], "matches", str(match_id), name)
    path = _fetch(f"{base}/matches/{match_id}/{name}", dest)
    if kind.endswith(".jsonl"):
        with open(path, "rb") as f:
            if f.read(40).startswith(b"version https://git-lfs"):
                os.remove(path)
                raise RuntimeError(f"{name}: got a Git LFS pointer, not data")
    return path


def load_tracking_frames(match_id: int, frames, dirs: dict, cfg: dict = CFG) -> dict:
    """Stream tracking JSONL and retain only requested frames.

    Returns {frame: {'ball': (x, y) | None, 'players': {pid: (x, y, is_detected)}}}.
    """
    want = set(int(f) for f in frames)
    out = {}
    with open(match_file(match_id, "tracking_extrapolated.jsonl", dirs, cfg), "rb") as f:
        for line in f:
            r = orjson.loads(line)
            fr = r["frame"]
            if fr not in want:
                continue
            b = r.get("ball_data") or {}
            ball = (b["x"], b["y"]) if b.get("x") is not None else None
            out[fr] = {
                "ball": ball,
                "players": {
                    p["player_id"]: (p["x"], p["y"], bool(p.get("is_detected")))
                    for p in r["player_data"]
                    if p.get("x") is not None
                },
            }
    return out


def load_matches_index(dirs: dict, cfg: dict = CFG) -> list:
    """Fetch and parse matches.json from SkillCorner open data."""
    path = _fetch(f"{cfg['raw_url']}/matches.json", os.path.join(dirs["data"], "matches.json"))
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
