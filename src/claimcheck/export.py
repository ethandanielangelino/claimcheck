"""Turn the trained model into ONNX files that run on an ordinary CPU, and check they agree.

python -m claimcheck.export --model claimcheck
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .model import MODELS, OnnxBackend, TorchBackend


def export(folder: Path) -> dict[str, Any]:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    class LogitsOnly(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    ids = torch.randint(5, 1000, (2, 48))
    full, small = folder / "model.onnx", folder / "model.int8.onnx"
    batch, length = torch.export.Dim("batch", min=1, max=256), torch.export.Dim("length", min=2)
    shapes = {0: batch, 1: length}
    torch.onnx.export(
        LogitsOnly().eval(),
        (ids, torch.ones_like(ids)),
        str(full),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={"input_ids": shapes, "attention_mask": shapes},
        dynamo=True,
        external_data=False,
    )
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QInt8)

    # Same inputs through both, with padding and a different shape from the export example.
    rng = np.random.default_rng(0)
    test_ids = rng.integers(5, 1000, (3, 200))
    mask = np.ones_like(test_ids)
    mask[1, 120:] = 0
    reference = TorchBackend(folder)(test_ids, mask)
    report = {
        "largest_difference_onnx": float(
            np.abs(OnnxBackend(full)(test_ids, mask) - reference).max()
        ),
        "largest_difference_int8": float(
            np.abs(OnnxBackend(small)(test_ids, mask) - reference).max()
        ),
        "megabytes_onnx": round(full.stat().st_size / 1e6, 1),
        "megabytes_int8": round(small.stat().st_size / 1e6, 1),
    }
    (folder / "export.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if report["largest_difference_onnx"] > 0.01:
        raise SystemExit("The ONNX model does not match PyTorch. Do not ship it.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="claimcheck")
    export(MODELS / parser.parse_args().model)
