# 维护指南

[项目首页](../README.md) · [模型与训练](model.md) · [评测与限制](evaluation.md) · [版本记录](../CHANGELOG.md)

代码和默认权重一起通过 Git 版本交付。`weights/tracknetv5-distilled.pt` 是命令入口默认加载的文件。修改算法时，先判断影响的是候选解码、球位、事件校准，还是 JSON 输出，再跑对应的测试与对照。

## 开发环境

在仓库根目录用已有 Conda 定义创建 Python 3.13 环境。环境中包含视频时间轴解析使用的 FFmpeg。

```bash
conda env create -f environment.yml
conda activate tennis-contact-distilled
python -m pip install -e '.[dev]'
python -m pytest -q
tennis-contact predict --help
```

已有该环境时，直接激活并执行后面三行。测试用 CPU 即可。默认权重文件必须随源码可用，测试会打开它核对事件分支、球头和校准读出。

## 修改后的验证

| 改动 | 需要确认的行为 |
| --- | --- |
| 取帧、窗口或解码 | 原生时间轴有效，按帧只解码一次。对照 `tests/test_data.py`、`tests/test_inference.py` |
| 事件解码或校准 | 命令入口的 `events` 含最终事件，时间仍基于原生 PTS。复核两个容差下的 TP、FP、FN，按来源和类别拆分 |
| 球头或权重 | 交付文件能加载。球坐标、可见性和置信度按原生帧一一对应。复核改变的球位指标和下游事件影响 |
| 输出字段 | 事件调用和 `--ball-positions` 调用各跑一次。确认 JSON 的字段、单位和保存方式符合 README |

GitHub Actions 在 `main` 的提交以及以它为目标的拉取请求上执行 [CPU 测试](../.github/workflows/tests.yml)。这些用例检查代码和权重的行为。新模型的精度需要用真实标注额外验证。

## 发布与回退

1. 从现用版本记录原始结果。同一份原片、标注、设备和精度下比较候选。
2. 在开发集定好阈值，再对留出片评分。比较 ±50 ms / ±100 ms、击球 / 落地、命中 / 误报 / 漏检。需要改球位模型时同时记录显隐与定位结果。
3. 更新 `pyproject.toml` 版本、[版本记录](../CHANGELOG.md) 和[评测](evaluation.md)。把可加载的默认权重随代码提交。用真实 MP4 或 MOV 走一次 CLI，确认解码统计和输出字段。
4. 合入 `main`，确认自动测试通过后标记对应的 Git 版本。需要回退时从相同历史版本取代码和权重。v1.0.0 对照代码与权重可从 [c2699c2](https://github.com/ZSHYC/tennis-contact-rgb-distilled/tree/c2699c2) 取回。

原始训练数据、私有比赛视频、批量输出和实验缓存留在研究环境。仓库保留运行当前交付版所需的代码、权重、文档和测试。
