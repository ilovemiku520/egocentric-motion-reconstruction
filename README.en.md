# Egocentric body and hand reconstruction

[简体中文](README.md) · **English**

[Watch the demo](demo.mp4) (43.5 s, silent) · [Technical report in Chinese · DOI 10.5281/zenodo.25840241](https://doi.org/10.5281/zenodo.25840241)

This example follows a person moving through a room and handling objects. It uses calibrated stereo video and inertial measurements to recover camera motion, estimates the body and hands, then fits contacts between fingers and objects. The close-up of the stick shows reconstructed fingertip surfaces. The physics replay uses simpler collision shapes and assumed material properties. Neither provides measured contact forces.

## Reading the code

- [Body](source/run_body.py) combines stereo motion, visual features, wrist observations, foot templates and a motion prior.
- [Hands](source/run_upstream.py) refines landmarks and produces body and hand tracks at the camera frame rate.
- [Contact](source/run_refinement.py) fits scene objects, fills gaps in finger observations and refines the grasp.
- [Replay](source/replay.py) checks simulated motion. The [viewer](viewer/demo.py) renders the presentation.

The demo plays independently. This repository contains no raw recording, sensor logs, annotation tables, model weights, hand mesh, fitted priors, object tracks, result arrays or evaluation tables. The video includes excerpts of the recording. The code retains clip-specific frame windows, crop geometry, thresholds, solver parameters and editing choices. Applying it to another capture requires adapting those settings and the input checks.

## Local checks

The reference environment used 64-bit Windows, Python 3.13, CPU PyTorch and FFmpeg on PATH. Use an isolated environment and a fresh writable copy. From `source/` in PowerShell, replace the paths with private directories outside the checkout.

```powershell
python -m pip install -r upstream-requirements.txt
$env:POSE_ANNOTATIONS = (Resolve-Path "ANNOTATIONS").Path
python -B run_upstream.py "RECORDING" --weights "WEIGHTS" --check-only
```

The check validates the recording sidecars, model files and tools. It does not validate the annotations. The original recording directory contains one each of `*.mp4`, `*.cam_index.txt`, `*.imu.csv` and `*-calibration.json`. The runner expects 4,509 frames, 45,091 IMU samples and two 1920 x 1200 views arranged right then left. Place [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) as `model.safetensors`, [AvatarPoser](https://github.com/eth-siplab/AvatarPoser/releases) as `avatarposer.pth` and [Google Hand Landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) as `hand_landmarker.task` in the weights directory. The runners pin file hashes.

With matching inputs and toe annotations, omit `--check-only` to run the upstream pipeline. Later stages also require private intermediates such as stirrer detections, scene geometry and fitted hand priors. The viewer requires the result files, [viewer dependencies](viewer/requirements.txt) and `viewer/assets/right.glb`. Replay also needs MuJoCo. The result checks in `verify.py` depend on the omitted results. This checkout alone cannot regenerate the demonstration.

## Private annotations

[The loader](source/clip_inputs.py) reads headerless, comma-separated numbers from `POSE_ANNOTATIONS`. Start each row with a zero-based integer frame index. Sort by frame. Only the toe file permits multiple rows per frame. Object coordinates use native crop pixels, left eye first, then right. Match point order across both eyes.

| File | Columns | Row contents |
| --- | ---: | --- |
| `toes.csv` | 3 | 10 Hz sample index, integer x and y at the toe center in the 768 x 480 left image |
| `door.csv` | 25 | 30 Hz frame, six (x, y) pairs per eye for four front and two rear switch-housing corners in [this order](source/objects/door/init.py) |
| `drawer.csv` | 9 | 30 Hz frame, two (x, y) pairs per eye for the outer lip endpoints |
| `handle.csv` | 6 | 30 Hz frame, x and y of the visible corner in each eye, then the outer edge angle in degrees from downward vertical, positive toward image left |

## License

The original code and documentation in this repository are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Section 2 defines the exclusion for Anthropic and related parties.

The license excludes the demo video and the underlying recording. Third-party components and materials retain their own licenses, listed below.

## Credits

The [AvatarPoser notice](source/licenses/AvatarPoser-MIT.txt), [Apache 2.0 terms](source/licenses/Apache-2.0.txt) and [WebXR generic hand notice](viewer/assets/LICENSE.md) are retained for their respective components. The viewer uses the [WebXR generic hand](https://github.com/immersive-web/webxr-input-profiles/tree/f4992299601614adbfefd398dc8e281556bb7444/packages/assets/profiles/generic-hand). The finger priors used [Arete Robotics Stereo Hands Sample](https://huggingface.co/datasets/arete-robotics/stereo-hands-sample/tree/33ab9703587b8575290472b21429f6e4f54284bf), derived from [Humanola Inc.](https://huggingface.co/datasets/humanola-inc/egocentric-sample) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These terms apply to their respective materials and do not grant rights to the recording or demo.
