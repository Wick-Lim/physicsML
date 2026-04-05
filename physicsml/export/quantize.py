from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


class GNSCalibrationDataReader(CalibrationDataReader):
    """Feeds calibration batches from a list of precomputed numpy arrays.

    Each item in `calibration_data` is a dict with keys:
        "node_features": np.ndarray (N, node_feat_dim) float32
        "edge_index":    np.ndarray (2, E)             int64
        "edge_features": np.ndarray (E, edge_feat_dim) float32
    """

    def __init__(self, calibration_data: list[dict[str, np.ndarray]]):
        self._data = iter(calibration_data)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._data, None)


def quantize_int8_static(
    fp32_onnx_path: str | Path,
    output_path: str | Path,
    calibration_data: list[dict[str, np.ndarray]],
    nodes_to_exclude: list[str] | None = None,
) -> Path:
    """Apply INT8 static quantization to an FP32 GNS ONNX model.

    scatter/gather ops that are not INT8-compatible in tract should be listed
    in nodes_to_exclude to keep them in FP32 (mixed precision).

    Args:
        fp32_onnx_path:   Path to the FP32 ONNX model
        output_path:      Where to write the INT8 model
        calibration_data: List of input dicts for calibration
        nodes_to_exclude: Node names to keep in FP32 (use onnx inspector to find names)

    Returns:
        Path to the quantized model.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reader = GNSCalibrationDataReader(calibration_data)

    quantize_static(
        model_input=str(fp32_onnx_path),
        model_output=str(output_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QOperator,
        per_channel=False,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
        nodes_to_exclude=nodes_to_exclude or [],
    )
    print(f"INT8 quantized model saved to: {output_path}")
    return output_path


def build_calibration_data(
    simulator,
    data_dir: Path,
    metadata: dict,
    n_samples: int = 50,
) -> list[dict[str, np.ndarray]]:
    """실제 GNSDataset validation split에서 캘리브레이션 데이터 생성.

    simulator._encoder_preprocessor()를 사용해 실제 추론과 동일한 입력 분포를 반영.

    Returns:
        list of dicts with keys: "node_features", "edge_index", "edge_features"
    """
    from physicsml.data.dataset import GNSDataset

    ds = GNSDataset(Path(data_dir), "valid", metadata, training=False)
    calibration_data = []
    simulator.eval()

    for i in range(min(n_samples, len(ds))):
        sample = ds[i]
        pos_seq = sample["position_sequence"]        # (N, seq_len, dim)
        pt = sample["particle_types"]                # (N,)
        n_per = torch.tensor([sample["n_particles"]])

        with torch.no_grad():
            node_feat, edge_idx, edge_feat = simulator._encoder_preprocessor(
                pos_seq, n_per, pt
            )

        calibration_data.append({
            "node_features": node_feat.numpy().astype(np.float32),
            "edge_index":    edge_idx.numpy().astype(np.int64),
            "edge_features": edge_feat.numpy().astype(np.float32),
        })

    print(f"Calibration data: {len(calibration_data)} samples")
    return calibration_data
