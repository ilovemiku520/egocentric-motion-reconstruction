"""Reconstruct the sample's 22-joint body track with local CPU inference."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SAMPLES = 1503
WEIGHTS = {
    "model.safetensors": (88249960, "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"),
    "avatarposer.pth": (16515227, "02f8888e807579771a7e9959160d1461b62b7112a1e99557aae76bedc46f9e76"),
}
STAGES = (
    "motion/head", "motion/track", "motion/fit", "motion/close",
    "features/encode", "motion/graph", "stereo",
    "arms/track", "measure", "legs/detect",
    "body/imu/events", "body/observe", "body/still", "body/events",
    "body/solve_new", "body/train_wrists", "body/refine_new", "body/prior_new", "body/place",
)


def exactly_one(recording, pattern):
    matches = list(recording.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly one {pattern} in the recording directory.")
    return matches[0]


def validate(recording, weights):
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.13 for the reference package versions.")
    import numpy as np
    import cv2
    import scipy
    import safetensors.torch
    import torch
    for pkg in ("numpy", "scipy", "torch", "safetensors"):
        print(pkg, importlib.metadata.version(pkg))
    print("OpenCV", cv2.__version__)

    video = exactly_one(recording, "*.mp4")
    camera = exactly_one(recording, "*.cam_index.txt")
    imu = exactly_one(recording, "*.imu.csv")
    calibration = exactly_one(recording, "*-calibration.json")
    cal = json.loads(calibration.read_text(encoding="utf-8"))
    if cal["eye_order"]["layout"] != "right-left" or cal["eye_order"]["cam0_eye"] != "left":
        raise SystemExit("This sample expects right-left stereo with cam0 as the left eye.")
    if cal["value0"]["resolution"] != [[1920, 1200], [1920, 1200]]:
        raise SystemExit("Unexpected per-eye calibration resolution.")
    ct = np.loadtxt(camera)
    it = np.loadtxt(imu, skiprows=1, delimiter=",", usecols=0)
    if ct.shape != (4509,) or it.shape != (45091,) or not np.all(np.diff(ct)>0) or not np.all(np.diff(it)>0):
        raise SystemExit("The camera index or IMU file differs from the expected sample.")
    for name, (size, sha) in WEIGHTS.items():
        path = weights / name
        if not path.is_file() or path.stat().st_size != size:
            raise SystemExit(f"Missing or incorrect {name}. See the model links in the repository README.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise SystemExit(f"Unexpected SHA-256 for {name}.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("Install FFmpeg on PATH before running this script.")
    subprocess.run([ffmpeg, "-version"], check=True, stdout=subprocess.DEVNULL)
    print("Recording sidecars, both model files and FFmpeg passed the preflight check.")
    return video, ffmpeg


def extract_frames(video, ffmpeg):
    target = ROOT / "frames"
    target.mkdir(exist_ok=True)
    # Keep the exact frame selection and resize used for the template coordinates.
    subprocess.run([
        ffmpeg, "-nostdin", "-n", "-hide_banner", "-loglevel", "error", "-xerror",
        "-protocol_whitelist", "file", "-f", "mov", "-threads", "4", "-i", str(video),
        "-filter_threads", "2", "-vf", "select='not(mod(n,3))',scale=1536:480:flags=area",
        "-fps_mode", "passthrough", "-q:v", "2", "-threads", "2",
        "-start_number", "0", "frames/%04d.jpg",
    ], cwd=ROOT, check=True)
    if {p.name for p in target.glob("*.jpg")} != {f"{i:04d}.jpg" for i in range(SAMPLES)}:
        raise SystemExit("Unexpected decoded frame inventory.")


def run_stages(recording, weights, stages=STAGES):
    env = dict(os.environ, DATASET=str(recording), BODY_WEIGHTS=str(weights))
    for key in ("PYTHONPATH", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = "1"
    for number, name in enumerate(stages, start=1):
        print(f"[{number}/{len(stages)}] {name}", flush=True)
        args = [sys.executable, "-B", "-s", "-X", "utf8", name + ".py"]
        if name.startswith("motion/") or name == "body/imu/events":
            args.append(str(recording))
        subprocess.run(args, cwd=ROOT, env=env, check=True)


def check_output():
    import numpy as np
    result = ROOT / "body" / "pose-body.npz"
    with np.load(result, allow_pickle=False) as pose:
        if pose["J"].shape != (SAMPLES, 22, 3) or not np.isfinite(pose["J"]).all():
            raise RuntimeError("Missing or invalid joint positions.")
        if not np.array_equal(pose["index"], 3 * np.arange(SAMPLES)):
            raise RuntimeError("Frame indexing mismatch.")
        print(f"Reopened {result.name} with {len(pose['J'])} samples and {len(pose['events'])} proposed contacts.")
    with (ROOT / "body" / "joints-body.csv").open("rb") as stream:
        print("joints-body.csv SHA-256", hashlib.file_digest(stream, "sha256").hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Folder with the MP4, camera index, IMU CSV and calibration JSON")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights", help="Local folder with the two model files")
    parser.add_argument("--check-only", action="store_true", help="Check inputs and software without writing frames or poses")
    args = parser.parse_args()
    recording, weights = args.recording.resolve(), args.weights.resolve()
    video, ffmpeg = validate(recording, weights)
    if args.check_only:
        return
    if any((ROOT / "frames").glob("*.jpg")) or (ROOT / "body/pose-body.npz").exists():
        raise SystemExit("Use a fresh source directory to avoid overwriting a previous run.")
    extract_frames(video, ffmpeg)
    run_stages(recording, weights)
    check_output()


if __name__ == "__main__":
    main()

