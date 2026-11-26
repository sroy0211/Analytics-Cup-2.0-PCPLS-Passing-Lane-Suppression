"""Verify exact numerical parity against v3.3 notebook outputs (tolerance 1e-3)."""

import argparse
import json
import os
import sys

from pcpls.config import get_dirs

TOL = 1e-3


def _close(actual, expected, tol=TOL):
    return actual is not None and abs(float(actual) - float(expected)) <= tol


def main():
    parser = argparse.ArgumentParser(description="Check parity with v3.3 reference metrics.")
    parser.add_argument("--base-dir", default=None)
    args = parser.parse_args()

    dirs = get_dirs(args.base_dir)
    vm_path = os.path.join(dirs["metrics"], "validation_metrics.json")
    gs_path = os.path.join(dirs["metrics"], "gate_status.json")

    with open(vm_path, "r", encoding="utf-8") as f:
        vm = json.load(f)
    with open(gs_path, "r", encoding="utf-8") as f:
        gs = json.load(f)

    M = vm["metrics"]
    timing_by_snap = {r["snapshot"]: r["beta"] for r in M.get("timing", {}).get("rows", [])}

    checks = [
        ("n_lanes", M["data"]["n_lanes"], 39625, M["data"]["n_lanes"] == 39625),
        ("H1 decisions", M["H1"]["n"], 8757, M["H1"]["n"] == 8757),
        ("H1 beta", M["H1"]["value"], -0.539, _close(M["H1"]["value"], -0.539)),
        ("H1 ci_low", M["H1"]["ci_low"], -0.647, _close(M["H1"]["ci_low"], -0.647)),
        ("H1 ci_high", M["H1"]["ci_high"], -0.426, _close(M["H1"]["ci_high"], -0.426)),
        ("H1b beta (+xPass)", M["H1b"]["value"], -0.345, _close(M["H1b"]["value"], -0.345)),
        ("H2 beta", M["H2"]["value"], 0.949, _close(M["H2"]["value"], 0.949)),
        ("H2 fail open", M["H2"]["p_fail_open"], 0.055, _close(M["H2"]["p_fail_open"], 0.055)),
        ("H2 fail blocked", M["H2"]["p_fail_blocked"], 0.130, _close(M["H2"]["p_fail_blocked"], 0.130)),
        ("H3 reliability", M["H3"]["value"], 0.836, _close(M["H3"]["value"], 0.836)),
        ("H3 within_position", M["H3"]["within_position"], 0.668, _close(M["H3"]["within_position"], 0.668)),
        ("timing 0.3 s beta", timing_by_snap.get("0.3 s"), -0.577, _close(timing_by_snap.get("0.3 s"), -0.577)),
        ("timing 1.0 s beta", timing_by_snap.get("1.0 s"), -0.380, _close(timing_by_snap.get("1.0 s"), -0.380)),
        ("S6 shot model beta", M["S6"]["value"], -1.306, _close(M["S6"]["value"], -1.306)),
        ("qualified players", M["threat_denied"]["n_qualified"], 92, M["threat_denied"]["n_qualified"] == 92),
        ("gate_passed", gs.get("gate_passed"), True, bool(gs.get("gate_passed")) is True),
    ]

    all_ok = True
    for name, actual, expected, ok in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"[{status}] {name:22s} actual={actual!r}  expected={expected!r}")

    print("\nOVERALL:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
