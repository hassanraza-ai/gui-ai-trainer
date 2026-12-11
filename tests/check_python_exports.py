"""Compare exported PyTorch files to TensorFlow.js and check the ONNX graph."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import onnx
import torch


def validate(root):
    torch.set_num_threads(1)
    for payload in sorted(root.glob("*.json")):
        name = payload.stem
        record = json.loads(payload.read_text())
        onnx.checker.check_model(str(root / f"{name}.onnx"))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with ZipFile(root / f"{name}.zip") as archive:
                for asset in ("model.py", "weights.safetensors", "manifest.json", "backbone.onnx", "forge_spectrum.py"):
                    if asset in archive.namelist():
                        (folder / asset).write_bytes(archive.read(asset))
            spec = importlib.util.spec_from_file_location("model", folder / "model.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.ForgeModel(folder).eval()
            with torch.inference_mode():
                values = model(torch.tensor(record["input"]).reshape(record["shape"])).flatten()
            torch.testing.assert_close(values, torch.tensor(record["expected"]), rtol=1e-4, atol=1.5e-4)
            if name == "audio":
                raw = subprocess.check_output([sys.executable, str(folder / "model.py"), str(root / "tone.wav")], text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
                torch.testing.assert_close(torch.tensor(json.loads(raw)).flatten(), torch.tensor(record["expected"]), rtol=1e-4, atol=1.5e-4)
            if name == "regression":
                prep = model.manifest["preprocessing"]
                torch.testing.assert_close(module.encode_row({"x": "3", "y": "B"}, prep), torch.tensor([[1.0, 2.0]]))
                torch.testing.assert_close(module.encode_row({"y": "Unknown"}, prep), torch.tensor([[0.0, 0.0]]))
        print(f"{name}: ONNX checker and PyTorch prediction passed")


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
