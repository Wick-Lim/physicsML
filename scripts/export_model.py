#!/usr/bin/env python3
"""Export a trained GNS model to ONNX (FP32) and optionally INT8 quantized."""

import argparse
from pathlib import Path

import torch

from physicsml.config.defaults import ModelConfig
from physicsml.data.utils import load_metadata
from physicsml.export.onnx_export import export_to_onnx, save_model_config
from physicsml.export.quantize import build_calibration_data, quantize_int8_static
from physicsml.models.simulator import LearnedSimulator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export GNS model to ONNX + INT8")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="export/onnx")
    p.add_argument("--quantize", action="store_true", help="Also produce INT8 model")
    p.add_argument("--n_calib_samples", type=int, default=50,
                   help="Number of calibration samples for INT8 quantization")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    metadata = load_metadata(data_dir)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    # Restore model architecture from checkpoint (fallback to defaults if absent)
    saved_cfg = ckpt.get("model_config", {})
    model_cfg = ModelConfig(
        dim=metadata["dim"],
        connectivity_radius=metadata["default_connectivity_radius"],
        latent_dim=saved_cfg.get("latent_dim", 128),
        num_mp_steps=saved_cfg.get("num_mp_steps", 10),
    )
    model = LearnedSimulator(model_cfg, metadata)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # FP32 ONNX export
    fp32_path = output_dir / "gns_model.onnx"
    export_to_onnx(model, fp32_path)

    # model_config.json: Rust PhysicsEngine 초기화에 필요한 모든 정보
    save_model_config(model, output_dir / "model_config.json")

    if args.quantize:
        calib_data = build_calibration_data(
            model, data_dir, metadata, n_samples=args.n_calib_samples
        )
        int8_path = output_dir / "gns_model_int8.onnx"
        quantize_int8_static(fp32_path, int8_path, calib_data)


if __name__ == "__main__":
    main()
