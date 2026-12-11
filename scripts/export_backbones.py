"""Build Forge's frozen Apache-2.0 feature extractors.

Dependencies: CPU torch, torchvision, timm, onnx, onnxruntime and safetensors.
Run from the repository root. Source revisions are pinned below.
"""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
import timm
from safetensors.torch import load_file

SOURCES = {
    "mobilenet-v3-small": ("mobilenetv3_small_100.lamb_in1k", "76b303ec28c466e9df37f4745dfb7aef20ab87ae"),
    "efficientnet-lite0": ("tf_efficientnet_lite0.in1k", "e074755b39c3cd8ca77d917a7cfb62e70da6bf88"),
}
SIZE = 224


class Extractor(torch.nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(config["mean"]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(config["std"]).reshape(1, 3, 1, 1))

    def forward(self, pixels):
        rgb = pixels.permute(0, 3, 1, 2)
        return self.model((rgb - self.mean) / self.std)


def build(key, source, revision, folder):
    url = f"https://huggingface.co/timm/{source}/resolve/{revision}/model.safetensors"
    local = folder / f"{source}-{revision}.safetensors"
    if not local.exists():
        temporary = local.with_suffix(".part")
        urllib.request.urlretrieve(url, temporary)
        temporary.rename(local)
    full = timm.create_model(source, pretrained=False)
    full.load_state_dict(load_file(local))
    config = timm.data.resolve_model_data_config(full)
    full.reset_classifier(0)
    model = Extractor(full.eval(), config).eval()
    x = torch.linspace(0.0, 1.0, SIZE * SIZE * 3).reshape(1, SIZE, SIZE, 3)
    target = Path(f"public/backbones/{key}-v1.onnx")
    torch.onnx.export(model, x, str(target), input_names=["input"], output_names=["features"],
                      dynamic_axes={"input": {0: "batch"}, "features": {0: "batch"}}, opset_version=13,
                      dynamo=False, export_params=True, do_constant_folding=True)
    graph = onnx.load(target)
    graph.producer_name = "Forge"
    graph.doc_string = f"Frozen ImageNet-1k features from timm/{source}@{revision}. Apache-2.0."
    onnx.checker.check_model(graph)
    onnx.save(graph, target)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    runner = onnxruntime.InferenceSession(str(target), sess_options=options, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(x).numpy()
    got = runner.run(["features"], {"input": x.numpy()})[0]
    np.testing.assert_allclose(got, expected, atol=0.0002, rtol=0.0002)
    return {"features": got.shape[1], "parameters": sum(weight.numel() for weight in full.parameters()),
            "size": SIZE, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "source": f"https://huggingface.co/timm/{source}/tree/{revision}", "bytes": target.stat().st_size}


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(os.environ.get("FORGE_MODEL_CACHE", "node_modules/.forge-model-weights"))
    root.mkdir(parents=True, exist_ok=True)
    results = {key: build(key, source, revision, root) for key, (source, revision) in SOURCES.items()}
    Path("src/ml/backbone-manifest.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
