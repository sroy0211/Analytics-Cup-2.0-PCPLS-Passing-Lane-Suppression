"""Optional 3D body-pose extension with SHA-256 verification against SkillCorner MANIFEST."""

import gzip
import hashlib
import json
import math
import os
import time
import zipfile

import numpy as np
import orjson
import pandas as pd

from pcpls.config import CFG
from pcpls.data import _fetch
from pcpls.lanes import make_choice_sets
from pcpls.models import H1_X, fit_clogit

POSE_MATCHES = [1925299, 1996435]


def download_pose(mid: int, manifest: dict, dirs: dict) -> str:
    rel = manifest["matches"][str(mid)]["file"]
    spec = manifest["files"][rel]
    dest = os.path.join(dirs["data"], "bodypose", os.path.basename(rel))
    ok_flag = dest + ".verified"
    if os.path.exists(ok_flag):
        return dest
    _fetch(f"{manifest['base_url']}/{rel}", dest)
    if os.path.getsize(dest) != spec["size_bytes"]:
        os.remove(dest)
        raise RuntimeError(f"{rel}: size mismatch")
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != spec["sha256"]:
        os.remove(dest)
        raise RuntimeError(f"{rel}: checksum mismatch")
    with open(ok_flag, "w", encoding="utf-8") as f:
        f.write("ok")
    return dest


def iter_pose_lines(path: str):
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as fh:
            yield from fh
    else:
        with zipfile.ZipFile(path) as zf, zf.open(
            os.path.basename(path).replace(".zip", "")
        ) as fh:
            yield from fh


def facing_vector(j: dict):
    """Unit facing direction (pitch x/y) from shoulders (hips fallback); nose fixes sign."""
    for l, r in (("lShoulder", "rShoulder"), ("lHip", "rHip")):
        if l in j and r in j:
            lx, ly = j[l]["xyz"][:2]
            rx, ry = j[r]["xyz"][:2]
            fx, fy = (ly - ry), -(lx - rx)
            n = math.hypot(fx, fy)
            if n < 1e-6:
                continue
            fx, fy = fx / n, fy / n
            if "nose" in j:
                nx, ny = j["nose"]["xyz"][:2]
                if (nx - (lx + rx) / 2) * fx + (ny - (ly + ry) / 2) * fy < 0:
                    fx, fy = -fx, -fy
            return fx, fy
    return None


def pose_facings(path: str, tracking_frames) -> dict:
    """Return {tracking_frame: {player_id: (fx, fy)}} for requested 10-fps frames."""
    want = {int(round(2.5 * f)): f for f in tracking_frames}
    out = {}
    for line in iter_pose_lines(path):
        pf = int(line[10 : line.index(b",", 10)])
        if pf not in want:
            continue
        r = orjson.loads(line)
        out[want[pf]] = {
            p["player_id"]: fv
            for p in r["player_data"]
            if p.get("joints") and (fv := facing_vector(p["joints"])) is not None
        }
    return out


def run_pose_extension(
    lanes: pd.DataFrame,
    avail: pd.DataFrame,
    credits_all: pd.DataFrame,
    positions_all: pd.DataFrame,
    dirs: dict,
    cfg: dict = CFG,
    skip_pose: bool = False,
):
    """Run optional body-pose orientation check; auto-skips if Hugging Face is unreachable."""
    if skip_pose:
        print("Body-pose extension skipped (--skip-pose).")
        return None

    try:
        manifest_path = _fetch(
            f"{cfg['raw_url']}/bodypose/MANIFEST.json",
            os.path.join(dirs["data"], "bodypose", "MANIFEST.json"),
        )
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        sample = _fetch(
            f"{cfg['raw_url']}/bodypose/sample_1925299_phase406.jsonl.gz",
            os.path.join(dirs["data"], "bodypose", "sample_1925299_phase406.jsonl.gz"),
        )
        sf = pose_facings(sample, range(49795, 49919))
        fv = np.array([v for fr in sf.values() for v in fr.values()])
        print(
            f"Parser check on committed sample: {len(sf)} frames, {len(fv)} player facings, "
            f"|facing| = {np.linalg.norm(fv, axis=1).mean():.3f} (unit vectors)"
        )
    except Exception as e:
        print(f"Body-pose extension skipped (pose manifest not reachable: {type(e).__name__}).")
        return None

    pose_rows = []
    for mid in POSE_MATCHES:
        cache = os.path.join(dirs["cache"], f"{mid}_pose_facing.parquet")
        if os.path.exists(cache):
            pose_rows.append(pd.read_parquet(cache))
            continue
        try:
            t0 = time.time()
            path = download_pose(mid, manifest, dirs)
            frames = lanes.loc[
                (lanes["match_id"] == mid) & lanes["available_at_decision"], "snap_frame"
            ].unique()
            fac = pose_facings(path, frames)
            df_f = pd.DataFrame(
                [(mid, f, pid, fx, fy) for f, d in fac.items() for pid, (fx, fy) in d.items()],
                columns=["match_id", "frame", "player_id", "fx", "fy"],
            )
            df_f.to_parquet(cache, index=False)
            pose_rows.append(df_f)
            print(
                f"  match {mid}: {len(fac):,} frames with pose, "
                f"{len(df_f):,} player facings ({time.time() - t0:.0f}s)"
            )
        except Exception as e:
            print(
                f"  match {mid}: full pose file not reachable here ({type(e).__name__}); skipping."
            )

    if not pose_rows:
        print("Orientation-aware Omega not computed (full pose files unavailable).")
        return None

    try:
        return _orientation_check(pose_rows, lanes, avail, credits_all, positions_all)
    except Exception as e:
        print(f"Orientation-aware Omega not computed ({type(e).__name__}: {e}).")
        return None


def _orientation_check(pose_rows, lanes, avail, credits_all, positions_all):
    facing = pd.concat(pose_rows).set_index(["match_id", "frame", "player_id"])
    pl = avail[avail["match_id"].isin(POSE_MATCHES)][
        ["lane_uid", "match_id", "snap_frame", "origin_x", "origin_y", "rot"]
    ]
    c = credits_all.merge(pl, on=["lane_uid", "match_id"])
    pos_idx = positions_all.set_index(["match_id", "frame", "player_id"])[["x", "y"]]
    c = c.join(pos_idx, on=["match_id", "snap_frame", "defender_id"])
    c = c.join(facing, on=["match_id", "snap_frame", "defender_id"])
    bx, by = c["origin_x"] * c["rot"], c["origin_y"] * c["rot"]
    vx, vy = bx - c["x"], by - c["y"]
    vn = np.hypot(vx, vy).replace(0, np.nan)
    cos = (c["fx"] * vx + c["fy"] * vy) / vn
    c["w"] = np.where(c["fx"].notna(), 0.5 + 0.5 * cos.clip(lower=0).fillna(1), 1.0)
    om_o = c.assign(cw=c["credit"] * c["w"]).groupby("lane_uid")["cw"].sum().clip(upper=1)
    pc = make_choice_sets(lanes[lanes["match_id"].isin(POSE_MATCHES)])
    pc["omega_orient"] = pc["lane_uid"].map(om_o).fillna(0.0)
    b_s, ll_s = fit_clogit(pc, H1_X)
    b_o, ll_o = fit_clogit(pc, ["omega_orient"] + H1_X[1:], omega_col="omega_orient")
    res = {
        "n_decisions": int(pc["possession_id"].nunique()),
        "pose_coverage": float(c["fx"].notna().mean()),
        "beta_static": float(b_s["omega"]),
        "beta_orient": float(b_o["omega"]),
        "ll_static": float(ll_s),
        "ll_orient": float(ll_o),
    }
    print(f"Pose coverage: {res['pose_coverage'] * 100:.0f}% of credited defenders")
    print(
        f"H1 on two pose matches ({res['n_decisions']} decisions): "
        f"static={b_s['omega']:+.3f} (ll={ll_s:.1f}), orient={b_o['omega']:+.3f} (ll={ll_o:.1f})"
    )
    return res
