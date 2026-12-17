"""Clean CLI entry point for LS-ColorNet (`python -m ls_colornet ...`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .raw import CAL, calibrate


def main():
    parser = argparse.ArgumentParser(
        description="LS-ColorNet: IMX135 dual-green lens-shading illuminant estimation"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p_pred = commands.add_parser(
        "predict", help="predict illuminant [R/G, 1, B/G] for an uncorrected Bayer RAW"
    )
    p_pred.add_argument("raw", type=Path, help="path to Sony IMX135 .plain16 RAW")
    p_pred.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/pico_ls"),
        help="model directory containing pico_ls.ts, mixed_ls.pt, compact.ts, or lscolornet.pt",
    )
    p_pred.add_argument(
        "--device",
        default="auto",
        help="inference device: auto, cpu, or cuda",
    )

    p_cal = commands.add_parser(
        "calibrate", help="extract masked per-lamp lens-shading gain tables"
    )
    p_cal.add_argument("--root", type=Path, default=CAL)
    p_cal.add_argument("--output", type=Path, default=Path("artifacts/calibration.npz"))

    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate(args.root, args.output)
        return

    model_dir = args.model_dir
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(2)

    if (model_dir / "pico_ls.ts").is_file():
        from .pico import load_pico_model

        print(json.dumps(load_pico_model(model_dir, device).predict_raw(args.raw)))
    elif (model_dir / "mixed_ls.pt").is_file():
        from .mixed import predict_mixed_raw

        print(json.dumps(predict_mixed_raw(model_dir, args.raw, device)))
    elif (model_dir / "compact.ts").is_file():
        from .eval_utils import CompactModel

        print(json.dumps(CompactModel(model_dir, device).predict(args.raw)))
    elif (model_dir / "lscolornet.pt").is_file():
        from .joint import predict_raw

        print(json.dumps({"rgb": predict_raw(model_dir, args.raw, device)}))
    else:
        parser.error(f"No supported checkpoint found in {model_dir}")


if __name__ == "__main__":
    main()
