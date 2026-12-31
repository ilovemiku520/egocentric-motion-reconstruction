# 从头戴双目视频重建全身动作与指尖捏持

**简体中文** · [English](README.en.md)

[观看演示](demo.mp4)（43.5 秒，无声） · [阅读技术报告 · DOI 10.5281/zenodo.25840241](https://doi.org/10.5281/zenodo.25840241)

佩戴者低头看杯子时，握杯的手即使停在原处，也会在画面里移动。要判断手在房间里究竟动了多少，得先估计头戴相机本身的运动。这个项目用标定后的双目视频和惯性测量数据估计相机轨迹，再把手腕、脚尖等可见部位放回同一个三维坐标系，结合人体运动先验补全被遮挡的关节。

演示从双手握杯、行走和拉开抽屉开始，最后放大拇指和食指捏住木棒的过程。看这段特写时，可以分两步判断重建效果。

- **指腹离木棒有多近？** 固定同一帧，从不同角度观察两指与棒面之间的间隙。色块标出靠近棒面的皮肤区域。
- **手指能夹住木棒吗？** 在回放开始时放好木棒，随后让碰撞、摩擦和重力决定它的运动。仿真使用简化的碰撞形状和假设的材料参数。指腹色块表示几何距离，仿真结果也不能代替实测的接触力。

## 从哪里读代码

| 环节 | 入口 | 主要工作 |
| --- | --- | --- |
| 相机与全身 | [run_body.py](source/run_body.py) | 结合双目定位、视觉特征、腕部观测、脚尖模板和运动先验，估计全身姿态。 |
| 双手跟踪 | [run_upstream.py](source/run_upstream.py) | 细化关节位置，按相机帧率输出身体和双手的轨迹。 |
| 手与物体接触 | [run_refinement.py](source/run_refinement.py) | 拟合物体的形状与位置，补全丢失的手指观测，调整捏持姿态。 |
| 物理回放与渲染 | [replay.py](source/replay.py) · [demo.py](viewer/demo.py) | 重算木棒在重力下的运动，并渲染全身动作和手部特写。 |

## 仓库包含哪些内容

**可以直接观看演示视频。** 视频包含原始录制的片段。仓库没有提供完整原片、传感器日志、标注表、模型权重、手部网格、拟合后的先验、物体轨迹、结果数组或评测表。仅凭仓库中的文件无法重新生成整段演示。

代码保留了这次录制使用的帧区间、图像裁剪范围、检测阈值、求解器参数和剪辑设置。换用其他录制时，需要相应调整这些设置和输入检查。

## 在本地检查输入

参考环境为 64 位 Windows、Python 3.13 和 CPU 版 PyTorch。请将 FFmpeg 加入 `PATH`。建议在独立的 Python 环境和一份可写的项目副本中运行。

在 `source/` 目录打开 PowerShell，把 `ANNOTATIONS`、`RECORDING` 和 `WEIGHTS` 分别换成仓库外的标注、录制和权重目录。

```powershell
python -m pip install -r upstream-requirements.txt
$env:POSE_ANNOTATIONS = (Resolve-Path "ANNOTATIONS").Path
python -B run_upstream.py "RECORDING" --weights "WEIGHTS" --check-only
```

`--check-only` 会检查录制配套文件、模型和运行工具，不会检查标注内容。录制目录中应各有一个 `*.mp4`、`*.cam_index.txt`、`*.imu.csv` 和 `*-calibration.json`。当前程序按这份样例检查 4,509 个相机帧时间戳和 45,091 条 IMU 记录。双目画面左右并排，左半幅是右眼，右半幅是左眼，每只眼的分辨率为 1920 × 1200。

将下列文件放入权重目录。程序会核对文件大小和哈希值。

| 模型 | 文件名 |
| --- | --- |
| [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) | `model.safetensors` |
| [AvatarPoser](https://github.com/eth-siplab/AvatarPoser/releases) | `avatarposer.pth` |
| [Google Hand Landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) | `hand_landmarker.task` |

准备好匹配的输入和脚尖标注后，去掉 `--check-only` 可运行前面的重建步骤。后续拟合还需木棒检测结果、场景几何和手部先验等中间文件。渲染需要重建结果、[渲染依赖](viewer/requirements.txt) 和 `viewer/assets/right.glb`，物理回放还需 MuJoCo。[verify.py](verify.py) 用于核对已生成的结果。

## 私有标注格式

[标注读取程序](source/clip_inputs.py) 从 `POSE_ANNOTATIONS` 指定的目录读取无表头的 CSV 文件。每行以从 0 开始的整数帧索引开头，按帧排序。只有脚尖标注允许同一帧出现多行。物体坐标使用原分辨率裁剪图中的像素位置，标注顺序为先左眼、后右眼，两眼的点序必须一致。

| 文件 | 列数 | 每行的内容 |
| --- | ---: | --- |
| `toes.csv` | 3 | 10 Hz 采样索引，以及脚尖中心在 768 × 480 左眼图像上的整数坐标 x、y。 |
| `door.csv` | 25 | 30 Hz 帧索引，每只眼各 6 对坐标，依次标记开关外壳正面 4 个角点和背面 2 个角点。详见[角点顺序](source/objects/door/init.py)。 |
| `drawer.csv` | 9 | 30 Hz 帧索引，每只眼各 2 对坐标，标记抽屉外沿的两个端点。 |
| `handle.csv` | 6 | 30 Hz 帧索引、左眼和右眼中可见角点的 x、y 坐标，以及外边缘相对竖直向下方向的角度。角度以度为单位，向图像左侧偏转为正。 |

## 许可与致谢

本仓库的原创代码和文档采用 [MIT + NO CLAUDE 许可协议（MITNC-1.0）](LICENSE)。第 2 条列出了对 Anthropic 及其关联方的限制。演示视频和原始录制不在该协议的授权范围内。

第三方组件保留各自的许可声明，详见 [AvatarPoser](source/licenses/AvatarPoser-MIT.txt)、[Apache 2.0](source/licenses/Apache-2.0.txt) 和 [WebXR 通用手部模型](viewer/assets/LICENSE.md)。渲染程序使用了 [WebXR 通用手部模型](https://github.com/immersive-web/webxr-input-profiles/tree/f4992299601614adbfefd398dc8e281556bb7444/packages/assets/profiles/generic-hand)。

手指先验使用了 [Arete Robotics Stereo Hands Sample](https://huggingface.co/datasets/arete-robotics/stereo-hands-sample/tree/33ab9703587b8575290472b21429f6e4f54284bf)。该样本源自 [Humanola Inc.](https://huggingface.co/datasets/humanola-inc/egocentric-sample)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可协议。
