"""Launch the generated Gradio app and call its prediction API."""

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from gradio_client import Client, handle_file
from PIL import Image

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")


def check(root, fixture):
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory)
        with ZipFile(root / f"{fixture}.zip") as archive:
            assert set(archive.namelist()) == {"model.onnx", "model.json", "app.py", "README.md", "requirements.txt"}
            archive.extractall(stage)
        spec = importlib.util.spec_from_file_location("exported_app", stage / "app.py")
        app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(app)
        try:
            _, url, _ = app.demo.launch(prevent_thread_lock=True, quiet=True, show_error=True, share=False)
            client = Client(url, verbose=False)
            if fixture == "balanced":
                image = Image.new("RGB", (96, 48), (122, 33, 14))
                path = stage / "image.png"
                image.save(path)
                prediction = client.predict(handle_file(path), api_name="/predict")
                assert {item["label"] for item in prediction["confidences"]} == set(app.LABELS)
                assert np.isclose(sum(item["confidence"] for item in prediction["confidences"]), 1)
            else:
                result = client.predict(3, "B", api_name="/predict")
                expected = float(app.predict(np.asarray([[1.0, 2.0]], dtype=np.float32))[0])
                assert np.isclose(result, expected)
        finally:
            app.demo.close()
    print(f"{fixture}: Gradio server prediction passed", flush=True)


if __name__ == "__main__":
    fixtures = Path(sys.argv[1]).resolve()
    for model in ("balanced", "regression"):
        check(fixtures, model)
