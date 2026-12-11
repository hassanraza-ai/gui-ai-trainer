import { strToU8 } from 'fflate';
import type { Checkpoint } from '../data/db';
import spectrum from '../audio/forge_spectrum.py?raw';
import minilm from '../text/forge_minilm.py?raw';
import { headActivation, requiresCustomTransform } from './spec';
import { isAudio, isText, type Run } from '../domain';
import { checkpointWeights } from './onnx';

export const pytorchRuntime = `"""Forge model using channels-last inputs and original checkpoint weights."""

import json
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


class ForgeModel(torch.nn.Module):
    def __init__(self, folder=None):
        super().__init__()
        folder = Path(folder) if folder else Path(__file__).parent
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.backbone = None
        self.spatial = self.manifest["task"] in {"object-detection", "image-segmentation", "image-pose"}
        if not self.manifest.get("features_only") and (self.manifest["model"].get("backbone") or self.spatial):
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.backbone = ort.InferenceSession(str(folder / "backbone.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
        self.weights = torch.nn.ParameterDict({
            name.replace(".", "_"): torch.nn.Parameter(value, requires_grad=False)
            for name, value in load_file(str(folder / "weights.safetensors")).items()
        })

    def weight(self, name, key):
        prefix = f"{name}/{key}"
        for stored, tensor in self.weights.items():
            if stored == prefix or stored.startswith(prefix + "_"):
                return tensor
        raise KeyError(prefix)

    @staticmethod
    def activate(x, activation):
        return {
            "relu": torch.relu,
            "sigmoid": torch.sigmoid,
            "tanh": torch.tanh,
            "softmax": lambda value: torch.softmax(value, dim=-1),
            "linear": lambda value: value,
        }[activation](x)

    def forward(self, x):
        if self.backbone is not None:
            features = self.backbone.run(["spatial_features" if self.spatial else "features"], {"input": x.detach().cpu().numpy()})[0]
            x = torch.from_numpy(features).to(x.device)
        for spec in self.manifest["model"]["layers"]:
            if spec.get("disabled"):
                continue
            name = "layer_" + "".join(c if c.isascii() and c.isalnum() else "_" for c in spec["id"])
            kind = spec["type"]
            if kind == "dense":
                x = x @ self.weight(name, "kernel") + self.weight(name, "bias")
            elif kind in {"conv", "depthwise"}:
                if kind == "conv":
                    kernel = self.weight(name, "kernel").permute(3, 2, 0, 1)
                    groups = 1
                else:
                    raw = self.weight(name, "depthwise_kernel")
                    groups = raw.shape[2]
                    kernel = raw.permute(2, 3, 0, 1).reshape(-1, 1, raw.shape[0], raw.shape[1])
                stride = spec["stride"]
                height, width = x.shape[1:3]
                kh, kw = kernel.shape[-2:]
                ey = max(0, ((height - 1) // stride) * stride + kh - height)
                ex = max(0, ((width - 1) // stride) * stride + kw - width)
                padded = F.pad(x.permute(0, 3, 1, 2), (ex // 2, ex - ex // 2, ey // 2, ey - ey // 2))
                x = F.conv2d(padded, kernel, self.weight(name, "bias"), stride=stride, groups=groups).permute(0, 2, 3, 1)
            elif kind in {"maxpool", "avgpool"}:
                pool = F.max_pool2d if kind == "maxpool" else F.avg_pool2d
                x = pool(x.permute(0, 3, 1, 2), spec["size"]).permute(0, 2, 3, 1)
            elif kind == "gap":
                x = x.mean(dim=(1, 2))
            elif kind == "flatten":
                x = x.flatten(start_dim=1)
            elif kind == "reshape":
                x = x.reshape(x.shape[0], *spec["shape"])
            elif kind == "batchnorm":
                mean = self.weight(name, "moving_mean")
                variance = self.weight(name, "moving_variance")
                x = (x - mean) / torch.sqrt(variance + 0.001)
                x = x * self.weight(name, "gamma") + self.weight(name, "beta")
            if "activation" in spec:
                x = self.activate(x, spec["activation"])
        x = x @ self.weight("prediction", "kernel") + self.weight("prediction", "bias")
        x = self.activate(x, self.manifest["activation"])
        if self.spatial:
            return x.flatten(start_dim=1)
        target = self.manifest["preprocessing"].get("target")
        return x * target["scale"] + target["mean"] if target else x


def encode_row(row, preprocessing):
    values = []
    for feature in preprocessing["features"]:
        raw = str(row.get(feature["name"], "")).strip()
        if feature["kind"] == "number":
            try:
                scaled = (float(raw) - feature["mean"]) / feature["scale"]
                values.append(max(-1e6, min(1e6, scaled)) if scaled == scaled else 0.0)
            except ValueError:
                values.append(0.0)
        else:
            categories = feature["values"]
            if feature.get("encoding") == "ordinal":
                values.append(categories.index(raw) + 1 if raw in categories else 0)
            else:
                values.extend(float(raw == item) for item in categories)
                values.append(float(raw not in categories))
    return torch.tensor([values], dtype=torch.float32)


def encode_image(path, size, crop=True):
    import numpy as np
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    image = ImageOps.fit(image, (size, size), method=Image.Resampling.BILINEAR) if crop else image.resize((size, size), Image.Resampling.BILINEAR)
    background = Image.new("RGBA", image.size)
    background.alpha_composite(image)
    return torch.from_numpy(np.array(background.convert("RGB"), dtype=np.float32)[None] / 255)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run an exported Forge model.")
    parser.add_argument("input", help="An image file or a JSON object of feature values.")
    args = parser.parse_args()
    model = ForgeModel().eval()
    prep = model.manifest["preprocessing"]
    if prep["kind"] == "text":
        from forge_minilm import MiniLM

        root = Path(__file__).parent
        encoder = MiniLM(str(root / "minilm-v1.onnx"), (root / "minilm-v1-tokenizer.json").read_text(encoding="utf-8"))
        x = torch.from_numpy(encoder.encode(Path(args.input).read_text(encoding="utf-8")))
    elif prep["kind"] == "audio":
        from forge_spectrum import spectrum

        x = torch.from_numpy(spectrum(Path(args.input).read_bytes())[None])
    elif prep["kind"] in {"detection", "segmentation", "pose"}:
        x = encode_image(args.input, 224, crop=False)
    elif prep["kind"] == "image":
        x = encode_image(args.input, prep["size"])
    else:
        x = encode_row(json.loads(args.input), prep)
    with torch.inference_mode():
        print(json.dumps(model(x).tolist()))
`;

export function pytorchFiles(run: Run, checkpoint: Checkpoint, backbone?: ArrayBuffer): Record<string, Uint8Array> {
  if (requiresCustomTransform(run)) throw new Error('Python inference packages cannot run the custom table transform. Use the Forge project backup or the ONNX weights.');
  const tensors = checkpointWeights(checkpoint);
  const metadata: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
  let count = 0;
  for (const tensor of tensors) {
    metadata[tensor.name] = { dtype: 'F32', shape: tensor.shape, data_offsets: [count, count + tensor.values.byteLength] };
    count += tensor.values.byteLength;
  }
  const raw = strToU8(JSON.stringify(metadata));
  const length = Math.ceil(raw.byteLength / 8) * 8;
  const packed = new Uint8Array(8 + length + count);
  new DataView(packed.buffer).setBigUint64(0, BigInt(length), true);
  packed.fill(32, 8, 8 + length);
  packed.set(raw, 8);
  let offset = 8 + length;
  for (const tensor of tensors) {
    packed.set(new Uint8Array(tensor.values.buffer), offset);
    offset += tensor.values.byteLength;
  }
  const activation = headActivation(run);
  return {
    'model.py': strToU8(pytorchRuntime),
    ...(isAudio(run.task) ? { 'forge_spectrum.py': strToU8(spectrum) } : {}),
    ...(isText(run.task) ? { 'forge_minilm.py': strToU8(minilm) } : {}),
    'weights.safetensors': packed,
    'manifest.json': strToU8(JSON.stringify({ task: run.task, model: run.model, activation, preprocessing: run.preprocess, labels: run.labels.map(label => label.name) }, null, 2)),
    'requirements.txt': strToU8('torch\nsafetensors\nnumpy\nPillow\n' + (backbone || isText(run.task) ? 'onnxruntime\n' : '') + (isText(run.task) ? 'tokenizers\n' : '')),
    ...(backbone ? { 'backbone.onnx': new Uint8Array(backbone) } : {}),
    'README.md': strToU8('# Forge PyTorch export\n\nInstall with `pip install -r requirements.txt`. For `python model.py`, pass an image file, mono 16 kHz 16-bit PCM WAV, UTF-8 text file, or JSON object of feature values, depending on the task. The output order is in manifest.json.\n'),
  };
}
