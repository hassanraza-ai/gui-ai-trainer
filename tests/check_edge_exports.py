"""Execute exported mobile conversion notebooks and confirm their result archives."""

import json
import platform
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from run_bridge_notebook import run_notebook


def verify(folder, target):
    for name in ("balanced", "regression"):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "edge.zip"
            run_notebook(folder / f"{name}.ipynb", folder / f"{name}.forge-convert", result, "forge-edge-model.zip")
            with ZipFile(result) as archive:
                info = json.loads(archive.read("validation.json"))
                model = json.loads(archive.read("manifest.json"))
                assert info["target"] == target
                assert info["inputShape"][0] == 1 and info["inputShape"] == model["inputShape"]
                assert len(info["outputShape"]) == 2 and info["outputShape"][0] == 1
                validation = info["validation"]
                if target == "coreml" and platform.system() == "Linux":
                    assert validation["runtime"] == "Core ML specification"
                    assert validation["inputShape"] == model["inputShape"]
                    assert validation["probes"] == 0 and "maxAbsoluteError" not in validation
                    assert archive.getinfo("model.mlpackage/Data/com.apple.CoreML/model.mlmodel").file_size > 0
                else:
                    assert validation["runtime"] == ("Core ML" if target == "coreml" else "TensorFlow Lite")
                    assert validation["probes"] == 3
                    assert validation["maxAbsoluteError"] < 0.001
                expected = "model.tflite" if target == "tflite" else "model.mlpackage/Manifest.json"
                assert expected in archive.namelist()
                assert not any(filename.startswith("assets/") for filename in archive.namelist())
            print(f"{target} {name}: {validation['runtime']} validation passed ({validation['probes']} probes)", flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(), sys.argv[2])
