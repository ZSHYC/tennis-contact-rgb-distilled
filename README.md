# TennisContactNet · 球位蒸馏交付版

**输入一段网球原视频，输出击球时刻、落地时刻和逐帧球位。**

事件网络使用 720p RGB 识别网球动作。独立的三帧球位网络从 TrackNetV5 学习定位，部署时随事件网络一起运行。两条分支共用原视频解码，只需要一份 [27.6 MB 模型权重](weights/tracknetv5-distilled.pt)。

[快速开始](#快速开始) · [输出格式](#输出格式) · [模型结构与训练](docs/model.md) · [验收结果](docs/model.md#3-整场事件验收)

```mermaid
flowchart LR
    video["网球原视频"] --> rgb["原生 RGB 帧"]
    rgb --> event["720p 事件分支"]
    rgb --> ball["三帧球位分支"]
    event --> contacts["击球 / 落地时刻"]
    ball --> positions["逐帧坐标 / 置信度"]
    classDef input fill:#123A43,color:#FFFFFF,stroke:#2B7780
    classDef branch fill:#E0F2F1,color:#123A43,stroke:#32938D
    classDef output fill:#FFF3D6,color:#583B13,stroke:#C8891E
    class video,rgb input
    class event,ball branch
    class contacts,positions output
```

| 验收项目 | 结果 |
| --- | --- |
| BackMatch 09、10 完整原片 | 861 个复核事件，F1 **83.80%**（±50 ms）／**89.29%**（±100 ms） |
| TrackNet 第 10 场球位 | 同样报球 1,772 次时，10 像素内命中 **1,644** 次，教师 **1,294** 次 |
| 原生帧覆盖 | 两部 BackMatch 原片共 117,111 帧，逐帧解码一次并输出一个球位候选 |

## 快速开始

需要 Conda。环境定义提供 Python、PyTorch、OpenCV 和 FFmpeg。CUDA 推理需要支持 CUDA 的 PyTorch 和相应的显卡驱动。

```bash
git clone https://github.com/ZSHYC/tennis-contact-rgb-distilled.git
cd tennis-contact-rgb-distilled
conda env create -f environment.yml
conda activate tennis-contact-distilled
```

在仓库根目录运行，替换为自己的 MP4 或 MOV。命令默认加载仓库内的最终权重。

```bash
tennis-contact predict \
  --video /path/to/match.mp4 \
  --device cuda \
  --ball-positions \
  --output outputs/match.json
```

- 用 CPU 时，将 `--device cuda` 改为 `--device cpu`。
- 只需击球和落地时，省略 `--ball-positions`。
- 可用 `--checkpoint` 指定最终权重的存放路径。

## 输出格式

| JSON 字段 | 内容 |
| --- | --- |
| `frame_times` | 原生视频帧的显示时间戳，单位为秒 |
| `scores` | 每帧的 `[hit, bounce]` 分数，与 `frame_times` 同序 |
| `events` | 通过阈值的局部峰，含从 0 开始的帧号、相对开头的秒数、类型和分数 |
| `ball_positions` | 每个原生帧的 `[x, y, visibility]`，坐标归一化到 0–1 |
| `ball_detection_confidence` | 对应原生帧的校准后球位置信度 |
| `ball_detection_threshold` | 权重自带的报球阈值，当前约为 0.1593 |
| `cost` | 原生帧数、窗口数和推理耗时等统计 |

画点时先判断该帧置信度是否达到 `ball_detection_threshold`。坐标原点在左上角，像素坐标用 `x × 视频宽度` 和 `y × 视频高度` 换算。低置信度帧仍有一个候选坐标。

## 仓库内容

| 路径 | 用途 |
| --- | --- |
| [`src/tennis_contact/`](src/tennis_contact/) | 模型、视频取帧、推理和结果读出 |
| [`weights/tracknetv5-distilled.pt`](weights/tracknetv5-distilled.pt) | 事件参数、蒸馏球位参数及校准参数 |
| [`docs/model.md`](docs/model.md) | 结构图、监督信号、数据来源和结果 |
| [`tests/`](tests/) | 验证权重加载、时间轴、事件解码与单次视频解码 |
| [`LICENSES/NOTICE.md`](LICENSES/NOTICE.md) | X3D 实现的第三方授权说明 |

开发测试可在同一环境中运行 `python -m pip install -e '.[dev]'`，然后执行 `python -m pytest -q`。
