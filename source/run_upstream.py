"""Offline body, wrist and finger reconstruction. Run from a writable source copy."""
import argparse
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_body import ROOT, STAGES, validate

HAND_FILE = "hand_landmarker.task"
HAND_SHA = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

# Each script runs in a fresh interpreter. This also keeps the similarly named
# local solvers and their module-level working data separate.
PIPELINE = {
    'body': ["run_body"],
    'landmarks': ["landmarks/detect", "landmarks/hands", "landmarks/diagnosis/surfaces"],
    'clearance': [
        "clearance/hand/next", "clearance/hand/shell", "clearance/hand/solve", "clearance/model/circular",
        "clearance/solve",
        "clearance/solve --hands clearance/hand/next.npz --start clearance/body-vars.npy --steps 0.012:40,0.005:54,0.002:60 --out pass1.npz",
        "clearance/refine --hands clearance/hand/shell.npz --out pass2.npz --steps 0.023:70,0.009:65,0.004:75,0.0018:66",
        "clearance/refine --hands clearance/hand/result.npz --start clearance/pass2-vars.npy --out pass3.npz --steps 0.005:40,0.0018:65",
        "clearance/wrists clearance/pass3.npz clearance/pass3w.npz",
        "clearance/foot/solve", "clearance/foot/smooth_ik",
        "clearance/assemble clearance/pass3w.npz clearance/foot/smooth_ik.npz clearance/pose-clearance.npz",
    ],
    'palms': [
        "palms/palm/solve", "palms/rayfit", "palms/assemble rays25000.npz with-rays.npz",
        "palms/qa/scan", "palms/clear",
        "copy palms/pose-palms-final.npz palms/pose-palms.npz",
    ],
    'tracking': [
        "tracking/recover/recover", "tracking/recover/taper",
        "tracking/legs/observations", "tracking/legs/fit", "tracking/legs/regular", "tracking/legs/final",
        "copy tracking/legs/candidate.npz tracking/legs/result.npz",
        "tracking/track", "tracking/redetect", "tracking/anchors", "tracking/retrieve", "tracking/stabilize",
        "tracking/track --anchors", "tracking/native", "tracking/mesh", "tracking/edge", "tracking/pathfit", "tracking/occluded",
    ],
}


def check_inputs(recording, weights):
    validate(recording, weights)
    hand = weights / HAND_FILE
    if not hand.is_file() or hand.stat().st_size != 7819105 or hashlib.sha256(hand.read_bytes()).hexdigest() != HAND_SHA:
        raise SystemExit(f"Expected the reviewed {HAND_FILE}. See the model links in the repository README.")
    for name in ("tensorflow", "keras", "numba", "llvmlite", "Pillow"):
        print(name, version(name))
    scripts = set(STAGES)
    for group in PIPELINE.values():
        scripts.update(step.split()[0] for step in group if not step.startswith("copy "))
    for script in scripts:
        if not (ROOT / (script + ".py")).is_file():
            raise SystemExit(f"Missing stage {script}.py")
    print("Hand model, package metadata and stage files checked.")


def check_result(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        assert np.array_equal(z["index"], np.arange(4509))
        assert z["J"].shape == (4509, 22, 3) and np.isfinite(z["J"]).all()
        assert z["hands"].shape == (4509, 2, 21, 3)
        assert np.array_equal(np.isfinite(z["hands"]).all(axis=(-2, -1)), z["status"] > 0)
        assert z["axes"].shape == (4509, 2, 3, 3)
        assert z["angles"].shape == (4509, 2, 5, 5)
    print("Checked", path.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--start", type=int, choices=tuple(PIPELINE), default='body',
                        help="Start at this step in a tree with all prerequisite stages complete")
    args = parser.parse_args()
    recording, weights = args.recording.resolve(), args.weights.resolve()
    if not __debug__:
        raise SystemExit("Run without -O to retain the numerical and input checks.")
    for key in ("OPENBLAS", "BLIS", "NUMBA", "MKL", "OMP", "NUMEXPR"):
        os.environ[key + "_NUM_THREADS"] = "1"
    for key in ("PYTHONPATH", "PYTHONOPTIMIZE"):
        os.environ.pop(key, None)
    os.environ.update(DATASET=str(recording), BODY_WEIGHTS=str(weights))
    check_inputs(recording, weights)
    if args.check_only:
        return
    final = ROOT / "tracking/pose-tracking-30hz.npz"
    selected = tuple(PIPELINE)[tuple(PIPELINE).index(args.start):]
    for name in selected:
        if (ROOT / f"{name}/pose-{name}.npz").exists() or final.exists():
            raise SystemExit("Use a fresh working copy to avoid overwriting completed results.")
    for name in selected:
        group = PIPELINE[name]
        for step in group:
            stage, *options = step.split()
            print(f"[{name}] {step}", flush=True)
            if stage == "copy":
                shutil.copyfile(ROOT / options[0], ROOT / options[1])
                continue
            if stage == "run_body":
                options.extend((str(recording), "--weights", str(weights)))
            if stage == "landmarks/detect":
                options.append(str(weights / HAND_FILE))
            cmd = [sys.executable, "-B", "-s", "-u", "-X", "utf8", stage + ".py", *options]
            subprocess.run(cmd, cwd=ROOT, check=True)
    check_result(final)


if __name__ == "__main__":
    main()
