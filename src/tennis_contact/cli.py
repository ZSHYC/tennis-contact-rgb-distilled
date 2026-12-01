"""Run the released event and ball model on a source video."""

import argparse
import json
from pathlib import Path
from time import perf_counter


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def parser():
    root = argparse.ArgumentParser(description="TennisContactNet 网球击球、落地与球位推理")
    root.add_argument("--threads", type=int, default=4, help="PyTorch CPU 线程数")
    commands = root.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="对原视频推理并保存 JSON")
    predict.add_argument("--video", type=Path, required=True)
    predict.add_argument("--checkpoint", type=Path, default=Path("weights/tracknetv5-distilled.pt"))
    predict.add_argument("--device", default="cuda", help="例如 cuda、cuda:1 或 cpu")
    predict.add_argument("--precision", choices=("fp32", "fp16"))
    predict.add_argument("--ball-positions", action="store_true", help="导出每个原生帧的球位与置信度")
    predict.add_argument("--output", type=Path, required=True)
    return root


def main(argv=None):
    started = perf_counter()
    arguments = parser().parse_args(argv)
    if arguments.threads < 1:
        raise ValueError("threads 必须为正整数")

    import torch

    from .data import probe_video
    from .inference import predict_video
    from .model import load_model

    torch.set_num_threads(arguments.threads)
    model, metadata = load_model(arguments.checkpoint)
    if arguments.ball_positions or getattr(model, "event_calibration", None) is not None:
        import cv2

        # Pixel processing is already parallelized across frames.
        cv2.setNumThreads(1)
    options = {"frame_size": tuple(metadata["frame_size"])}
    if arguments.precision is not None:
        options["precision"] = arguments.precision
    if arguments.ball_positions:
        options["ball_positions"] = True
    result = predict_video(
        model, arguments.video, probe_video(arguments.video),
        device=arguments.device, thresholds=metadata["thresholds"], **options,
    )
    write_json(arguments.output, result)
    print(json.dumps({**result["cost"], "command_elapsed_seconds": perf_counter() - started}))
    return 0
