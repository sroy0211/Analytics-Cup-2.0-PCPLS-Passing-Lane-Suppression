"""Configuration constants and directory layout (no hardcoded Drive paths)."""

import os

DATA_COMMIT = "4340d27"   # SkillCorner/opendata commit the results are pinned to
CACHE_VERSION = "v3.1"    # bump whenever the lane schema changes

CFG = {
    "raw_url": f"https://raw.githubusercontent.com/SkillCorner/opendata/{DATA_COMMIT}/data",
    "media_url": f"https://media.githubusercontent.com/media/SkillCorner/opendata/{DATA_COMMIT}/data",
    "dev_match": 1925299,  # method developed on this match; held out from inference
    # Passing-lane geometry (fixed on dev match before inference)
    "half_angle_deg": 8.0,
    "min_width": 1.0,
    "max_width": 4.5,
    "origin_half_width": 0.6,
    "r_def": 1.3,
    "decay_mult": 1.5,
    # Decision snapshot: 0.5 s (5 frames @ 10 fps) before the pass
    "snapshot_offset": 5,
    # Lane quality filters
    "target_delta_max_m": 5.0,
    "excluded_phases": ["defending_direct"],
    # Inference & profiling thresholds
    "n_boot": 500,
    "alpha": 0.05,
    "seed": 42,
    "min_contests_profile": 30,
    "min_minutes_profile": 180,
}


def get_base_dir(base_dir=None) -> str:
    """Resolve output/cache root from argument, PCPLS_BASE_DIR env var, or ./analytics_cup."""
    if base_dir is not None:
        return os.path.abspath(str(base_dir))
    return os.path.abspath(os.environ.get("PCPLS_BASE_DIR", "./analytics_cup"))


def get_dirs(base_dir=None, data_commit=DATA_COMMIT, cache_version=CACHE_VERSION) -> dict:
    """Create and return the workspace subdirectories."""
    root = get_base_dir(base_dir)
    dirs = {
        k: os.path.join(root, v)
        for k, v in {
            "data": f"data/skillcorner_{data_commit}",
            "cache": f"cache/{cache_version}_{data_commit}",
            "metrics": "outputs/metrics",
            "figures": "outputs/figures",
            "dash": "dashboard",
        }.items()
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs
