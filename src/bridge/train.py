"""Train a Forge job and write model weights and metrics for browser import."""

import argparse
import hashlib
import io
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch import nn
from torch.nn import functional as F


def checksum(data):
    return hashlib.sha256(data).hexdigest()


SPATIAL = {"detection", "segmentation", "pose"}
DETECTION_GRID = 7
ANCHORS = 3
MASK_GRID = 28


def detection_target(boxes, labels):
    fields = 5 + labels
    values = np.zeros((DETECTION_GRID ** 2, ANCHORS, fields), dtype=np.float32)
    occupied = Counter()
    for box in sorted(boxes, key=lambda item: item["width"] * item["height"], reverse=True):
        x, y, width, height = (box[key] for key in ("x", "y", "width", "height"))
        cx = (x + width / 2) * DETECTION_GRID
        cy = (y + height / 2) * DETECTION_GRID
        column = min(DETECTION_GRID - 1, int(cx))
        row = min(DETECTION_GRID - 1, int(cy))
        cell = row * DETECTION_GRID + column
        anchor = occupied[cell]
        occupied[cell] += 1
        if anchor == ANCHORS:
            raise ValueError("Too many objects occupy one detection grid cell.")
        values[cell, anchor, :5] = (1, cx - column, cy - row, math.sqrt(width), math.sqrt(height))
        values[cell, anchor, 5 + box["label"]] = 1
    return values.reshape(-1)


def decoded_boxes(raw, labels):
    scores = 1 / (1 + np.exp(-np.clip(raw.reshape(-1, 5 + labels), -70, 70)))
    candidates = []
    for index, row in enumerate(scores):
        cell = index // ANCHORS
        label = int(row[5:].argmax())
        score = float(row[0] * row[5 + label])
        if score < 0.005:
            continue
        cx = (float(row[1]) + cell % DETECTION_GRID) / DETECTION_GRID
        cy = (float(row[2]) + cell // DETECTION_GRID) / DETECTION_GRID
        width, height = float(row[3]) ** 2, float(row[4]) ** 2
        x, y = max(0.0, cx - width / 2), max(0.0, cy - height / 2)
        width, height = min(1.0, cx + width / 2) - x, min(1.0, cy + height / 2) - y
        if min(width, height) >= 0.003:
            candidates.append(dict(x=x, y=y, width=width, height=height, label=label, score=score))

    def overlap(a, b):
        width = max(0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
        height = max(0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
        shared = width * height
        return shared / (a["width"] * a["height"] + b["width"] * b["height"] - shared)

    kept = []
    for box in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if not any(other["label"] == box["label"] and overlap(other, box) > 0.5 for other in kept):
            kept.append(box)
            if len(kept) == 70:
                break
    return kept


class ForgeDataset(torch.utils.data.Dataset):
    def __init__(self, archive, job, split):
        self.archive = archive
        self.run = job["run"]
        self.prep = self.run["preprocess"]
        self.columns = job["columns"]
        self.target = job["target"]
        self.samples = [sample for sample in job["samples"] if sample["split"] == split]
        self.augmentation = self.run["augment"] if split == "train" else None
        self.epoch = 0
        self.embeddings = None
        self.order = [label["id"] for label in self.run["labels"]]

    def __len__(self):
        return len(self.samples)

    def asset(self, sample):
        return self.archive.read("assets/" + sample["hash"])

    def image(self, sample, index):
        with Image.open(io.BytesIO(self.asset(sample))) as original:
            image = ImageOps.exif_transpose(original).convert("RGBA")
        spatial = self.prep["kind"] in SPATIAL
        size = 224 if spatial else self.prep["size"]
        appearance = self.augmentation or {}
        epoch = 0 if self.prep.get("backbone") else self.epoch
        rng = random.Random(self.run["config"]["seed"] + epoch * len(self) + index)
        zoom = 1 + rng.random() * appearance.get("crop", 0)
        width, height = image.size
        side = min(width, height) / zoom
        crop = None if spatial else ((width-side)/2, (height-side)/2, (width+side)/2, (height+side)/2)
        image = image.resize((size, size), Image.Resampling.BILINEAR, crop)
        if appearance.get("flip") and rng.random() < 0.5:
            image = ImageOps.mirror(image)
        if appearance.get("rotate"):
            degrees = rng.uniform(-appearance["rotate"], appearance["rotate"])
            image = image.rotate(degrees, Image.Resampling.BILINEAR)
        black = Image.new("RGBA", image.size, (0, 0, 0, 255))
        black.alpha_composite(image)
        image = black.convert("RGB")
        if appearance.get("jitter"):
            image = ImageEnhance.Brightness(image).enhance(1 + rng.uniform(-appearance["jitter"], appearance["jitter"]))
        if appearance.get("grayscale") and rng.random() < 0.5:
            image = ImageOps.grayscale(image).convert("RGB")
        if appearance.get("blur"):
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0, appearance["blur"])))
        return np.array(image, dtype=np.float32) / 255

    @staticmethod
    def number(raw):
        if raw.lower().startswith(("0x", "0b", "0o")):
            return float(int(raw, 0))
        return float(raw)

    def table(self, sample):
        row = dict(zip(self.columns, json.loads(self.asset(sample))))
        vector = []
        for feature in self.prep["features"]:
            raw = row[feature["name"]].strip()
            if feature["kind"] == "number":
                try:
                    value = self.number(raw)
                    scaled = (value - feature["mean"]) / feature["scale"] if math.isfinite(value) else 0.0
                    vector.append(max(-1e6, min(1e6, scaled)))
                except (ValueError, OverflowError):
                    vector.append(0.0)
            else:
                values = feature["values"]
                if feature.get("encoding") == "ordinal":
                    vector.append(values.index(raw) + 1 if raw in values else 0)
                else:
                    vector.extend(float(raw == option) for option in values)
                    vector.append(float(raw not in values))
        return np.asarray(vector, dtype=np.float32), row

    def __getitem__(self, index):
        sample = self.samples[index]
        row = None
        if self.embeddings is not None:
            x = self.embeddings[index]
        elif self.prep["kind"] == "audio":
            from forge_spectrum import spectrum

            x = spectrum(self.asset(sample))
        elif self.prep["kind"] == "image" or self.prep["kind"] in SPATIAL:
            x = self.image(sample, index)
        else:
            x, row = self.table(sample)
        kind = self.prep["kind"]
        if kind == "detection":
            y = detection_target(sample["boxes"], len(self.order))
        elif kind == "segmentation":
            y = sample["mask"]
        elif kind == "pose":
            y = sample["points"]
        elif self.prep.get("target"):
            target = self.prep["target"]
            y = [(self.number(row[self.target].strip()) - target["mean"]) / target["scale"]]
        else:
            y = [float(key in sample["labels"]) for key in self.order]
        return torch.as_tensor(x), torch.tensor(y, dtype=torch.float32)

    def freeze(self, runner):
        if not self.samples:
            return
        embeddings = []
        for start in range(0, len(self.samples), 8):
            batch = np.stack([self.image(self.samples[index], index) for index in range(start, min(start + 8, len(self)))])
            embeddings.append(runner.run(["spatial_features" if self.prep["kind"] in SPATIAL else "features"], {"input": batch})[0])
        self.embeddings = np.concatenate(embeddings)


class ForgeHead(nn.Module):
    """Use the browser's channels-last layout between layers."""

    def __init__(self, specs, shape, output_size):
        super().__init__()
        self.specs = [spec for spec in specs if not spec.get("disabled")]
        self.blocks = nn.ModuleList()
        for spec in self.specs:
            kind, width = spec["type"], shape[-1]
            block = nn.Identity()
            if kind == "dense":
                block = nn.Linear(width, spec["units"])
                shape = [spec["units"]]
            elif kind in ("conv", "depthwise"):
                groups = width if kind == "depthwise" else 1
                channels = groups * spec["filters"]
                stride = spec["stride"]
                block = nn.Conv2d(width, channels, spec["kernel"], stride=stride, groups=groups)
                shape = [math.ceil(shape[0]/stride), math.ceil(shape[1]/stride), channels]
            elif kind in ("maxpool", "avgpool"):
                size = spec["size"]
                shape = [shape[0]//size, shape[1]//size, width]
            elif kind == "gap":
                shape = [width]
            elif kind == "flatten":
                shape = [math.prod(shape)]
            elif kind == "reshape":
                shape = spec["shape"]
            elif kind == "batchnorm":
                block = (nn.BatchNorm2d if len(shape) == 3 else nn.BatchNorm1d)(width, eps=0.001, momentum=0.01)
            elif kind == "dropout":
                block = nn.Dropout(spec["rate"])
            self.blocks.append(block)
        self.prediction = nn.Linear(shape[-1], output_size)

    def forward(self, x):
        for spec, block in zip(self.specs, self.blocks):
            kind = spec["type"]
            if kind in ("conv", "depthwise"):
                x = x.permute(0, 3, 1, 2)
                height, width = x.shape[-2:]
                kernel, stride = spec["kernel"], spec["stride"]
                y = max(0, ((height - 1)//stride)*stride + kernel - height)
                z = max(0, ((width - 1)//stride)*stride + kernel - width)
                x = block(F.pad(x, (z//2, z-z//2, y//2, y-y//2))).permute(0, 2, 3, 1)
            elif kind in ("maxpool", "avgpool"):
                operation = F.max_pool2d if kind == "maxpool" else F.avg_pool2d
                x = operation(x.permute(0, 3, 1, 2), spec["size"]).permute(0, 2, 3, 1)
            elif kind == "gap":
                x = x.mean(dim=(1, 2))
            elif kind == "flatten":
                x = x.flatten(start_dim=1)
            elif kind == "reshape":
                x = x.reshape(x.shape[0], *spec["shape"])
            elif kind == "batchnorm":
                # Vector BatchNorm needs at least two examples to update running statistics.
                if x.ndim == 2 and self.training and x.shape[0] == 1:
                    x = F.batch_norm(x, block.running_mean, block.running_var, block.weight, block.bias, training=False, eps=block.eps)
                else:
                    x = block(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1) if x.ndim == 4 else block(x)
            else:
                x = block(x)
            activation = spec.get("activation", "linear")
            if activation == "softmax":
                x = torch.softmax(x, dim=-1)
            elif activation != "linear":
                x = {"relu": torch.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}[activation](x)
        return self.prediction(x)

    def forge_weights(self):
        output = []
        for spec, block in zip(self.specs, self.blocks):
            name = "layer_" + "".join(c if c.isascii() and c.isalnum() else "_" for c in spec["id"])
            kind = spec["type"]
            if kind == "dense":
                output.append((f"{name}/kernel", block.weight.T))
            elif kind == "conv":
                output.append((f"{name}/kernel", block.weight.permute(2, 3, 1, 0)))
            elif kind == "depthwise":
                kernel = block.weight.reshape(block.in_channels, spec["filters"], *block.kernel_size)
                output.append((f"{name}/depthwise_kernel", kernel.permute(2, 3, 0, 1)))
            elif kind == "batchnorm":
                output.extend((f"{name}/{key}", value) for key, value in [
                    ("gamma", block.weight), ("beta", block.bias),
                    ("moving_mean", block.running_mean), ("moving_variance", block.running_var),
                ])
            if kind in ("dense", "conv", "depthwise"):
                output.append((f"{name}/bias", block.bias))
        return output + [("prediction/kernel", self.prediction.weight.T), ("prediction/bias", self.prediction.bias)]


def measure(logits, actual, run):
    kind = run["preprocess"]["kind"]
    classes = len(run["labels"])
    if kind == "pose":
        known = (actual >= 0).float()
        loss = ((logits.sigmoid() - actual).square() * known).sum() / known.sum().clamp_min(1)
        return loss, None
    if kind == "segmentation":
        target = actual.long()
        scores = logits.reshape(-1, MASK_GRID ** 2, classes + 1).transpose(1, 2)
        weights = torch.where(target == 0, 0.35, 1.0)
        per_pixel = F.cross_entropy(scores, target, reduction="none")
        return (per_pixel * weights).sum() / weights.sum().clamp_min(1), None
    if kind == "detection":
        truth = actual.reshape(-1, DETECTION_GRID ** 2 * ANCHORS, classes + 5)
        prediction = logits.reshape_as(truth)
        present = truth[..., :1]
        positive = present.sum().clamp_min(1)
        unseen = 1 - present
        confidence = F.binary_cross_entropy_with_logits(prediction[..., :1], present, reduction="none")
        object_loss = (confidence * present).sum() / positive + 0.5 * (confidence * unseen).sum() / unseen.sum().clamp_min(1)
        box_loss = ((prediction[..., 1:5].sigmoid() - truth[..., 1:5]).square() * present).sum() / positive
        class_loss = F.binary_cross_entropy_with_logits(prediction[..., 5:], truth[..., 5:], reduction="none")
        return object_loss + 5 * box_loss + (class_loss * present).sum() / (positive * classes), None
    if run["task"] == "tabular-regression":
        loss = F.l1_loss if run["config"]["loss"] == "mae" else F.mse_loss
        return loss(logits, actual), F.l1_loss(logits, actual) * run["preprocess"]["target"]["scale"]
    if run["task"] == "image-multilabel":
        score = ((logits >= 0) == (actual >= 0.5)).float().mean()
        return F.binary_cross_entropy_with_logits(logits, actual), score
    target = actual.argmax(dim=1)
    return F.cross_entropy(logits, target), (logits.argmax(dim=1) == target).float().mean()


def rate_for(config, epoch):
    progress = (epoch - 1) / max(1, config["epochs"] - 1)
    multiplier = 1
    if config["schedule"] == "cosine":
        multiplier = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
    elif config["schedule"] == "step":
        multiplier = 0.5 ** math.floor(progress * 3)
    return config["learningRate"] * multiplier


def batches(dataset, config, training=False):
    sampler = None
    if training and config["balance"] and dataset.order:
        groups = [next(iter(sample["labels"]), "") for sample in dataset.samples]
        counts = Counter(groups)
        sampler = torch.utils.data.WeightedRandomSampler([1 / counts[group] for group in groups], len(groups))
    return torch.utils.data.DataLoader(dataset, batch_size=config["batchSize"], num_workers=0,
                                       sampler=sampler, shuffle=training and config["shuffle"] and sampler is None)


def train_epoch(model, dataset, run, device, optimizer=None):
    model.train(optimizer is not None)
    loss_total, score_total, seen = 0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in batches(dataset, run["config"], optimizer is not None):
            x, y = x.to(device), y.to(device)
            loss, score = measure(model(x), y, run)
            if not torch.isfinite(loss).item() or (score is not None and not torch.isfinite(score).item()):
                raise ValueError("Training diverged. Try reducing the learning rate.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            count = len(x)
            loss_total += loss.item() * count
            if score is not None:
                score_total += score.item() * count
            seen += count
    return loss_total / seen, score_total / seen if run["preprocess"]["kind"] not in SPATIAL else None


def predictions(model, dataset, run, device):
    model.eval()
    results = []
    kind = run["preprocess"]["kind"]
    classes = len(run["labels"])
    max_examples = 250 if kind in SPATIAL else 3000
    with torch.inference_mode():
        for x, y in batches(dataset, run["config"]):
            values = model(x.to(device)).cpu()
            if kind in {"detection", "segmentation"}:
                pass
            elif kind == "pose" or run["task"] == "image-multilabel":
                values = values.sigmoid()
            elif run["task"] != "tabular-regression":
                values = values.softmax(dim=-1)
            else:
                target = run["preprocess"]["target"]
                values = values * target["scale"] + target["mean"]
                y = y * target["scale"] + target["mean"]
            for actual, probs in zip(y, values):
                sample = dataset.samples[len(results)]
                item = {"sampleId": sample["id"]}
                if kind == "detection":
                    item["objects"] = decoded_boxes(probs.numpy(), classes)
                elif kind == "segmentation":
                    item["mask"] = probs.reshape(-1, classes + 1).argmax(dim=1).tolist()
                else:
                    item.update(actual=actual.tolist(), values=probs.tolist())
                results.append(item)
                if len(results) >= max_examples:
                    return results
    return results


def run_job(source, destination, device):
    with ZipFile(source) as archive:
        job = json.loads(archive.read("job.json"))
        if job["version"] != 1:
            raise ValueError("Unsupported Forge job version.")
        run = job["run"]
        config = run["config"]
        torch.manual_seed(config["seed"])
        train_data = ForgeDataset(archive, job, "train")
        val_data = ForgeDataset(archive, job, "val")
        for asset_hash in {sample["hash"] for sample in job["samples"]}:
            if checksum(archive.read("assets/" + asset_hash)) != asset_hash:
                raise ValueError("A dataset asset is corrupted.")
        if job.get("backboneHash"):
            import onnxruntime as ort

            backbone = archive.read("backbone.onnx")
            if checksum(backbone) != job["backboneHash"]:
                raise ValueError("Backbone integrity check failed.")
            settings = ort.SessionOptions()
            settings.intra_op_num_threads = 1
            settings.inter_op_num_threads = 1
            runner = ort.InferenceSession(backbone, settings, providers=["CPUExecutionProvider"])
            for data in (train_data, val_data):
                data.freeze(runner)
        if run["preprocess"]["kind"] == "text":
            from forge_minilm import MiniLM

            model_file, tokenizer_file = "minilm-v1.onnx", "minilm-v1-tokenizer.json"
            weights, tokenizer = archive.read(model_file), archive.read(tokenizer_file)
            if checksum(weights) != job["textHashes"][model_file] or checksum(tokenizer) != job["textHashes"][tokenizer_file]:
                raise ValueError("MiniLM integrity check failed.")
            encoder = MiniLM(weights, tokenizer.decode("utf-8"))
            for data in (train_data, val_data):
                data.embeddings = [encoder.encode(data.asset(sample).decode("utf-8"))[0] for sample in data.samples]
        kind = run["preprocess"]["kind"]
        classes = len(run["labels"])
        output_size = 1 if run["task"] == "tabular-regression" else classes
        if kind == "detection":
            output_size = ANCHORS * (5 + classes)
        elif kind == "segmentation":
            output_size = classes + 1
        elif kind == "pose":
            output_size = 2 * classes
        model = ForgeHead(run["model"]["layers"], list(train_data[0][0].shape), output_size).to(device)
        optimizers = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop}
        optimizer = optimizers[config["optimizer"]](model.parameters(), lr=config["learningRate"])
        history, best, best_loss, best_epoch = [], None, math.inf, 0
        started = time.monotonic()
        for epoch in range(1, config["epochs"] + 1):
            now = time.monotonic()
            train_data.epoch = epoch
            rate = rate_for(config, epoch)
            for group in optimizer.param_groups:
                group["lr"] = rate
            loss, score = train_epoch(model, train_data, run, device, optimizer)
            val_loss, val_score = train_epoch(model, val_data, run, device) if len(val_data) else (None, None)
            seconds = time.monotonic() - now
            history.append({"epoch": epoch, "loss": loss, "score": score, "valLoss": val_loss, "valScore": val_score,
                            "seconds": seconds, "learningRate": rate, "samplesPerSecond": len(train_data) / max(0.001, seconds)})
            print(f"Epoch {epoch}/{config['epochs']} | loss {loss:.4f} | validation {val_loss}", flush=True)
            measure_loss = val_loss if val_loss is not None else loss
            if measure_loss < best_loss - 0.00001:
                best = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
                best_loss, best_epoch = measure_loss, epoch
            if len(val_data) and config["patience"] and epoch - best_epoch >= config["patience"]:
                break
            if config["timeBudget"] and time.monotonic() - started >= config["timeBudget"] * 60:
                break
        model.load_state_dict(best)
        scored = val_data if len(val_data) else ForgeDataset(archive, job, "train")
        if not len(val_data):
            scored.augmentation = None
            if job.get("backboneHash"):
                scored.freeze(runner)
            elif kind == "text":
                scored.embeddings = train_data.embeddings
        evaluation = predictions(model, scored, run, device)

    specs, packed = [], bytearray()
    for name, tensor in model.forge_weights():
        value = tensor.detach().cpu().numpy().astype("<f4", copy=False)
        specs.append({"name": name, "shape": list(value.shape)})
        packed.extend(value.tobytes())
    result = {
        "version": 1, "jobId": job["jobId"], "datasetHash": run["datasetHash"], "device": device,
        "epoch": best_epoch, "metrics": history, "predictions": evaluation, "evaluatedOn": "val" if len(val_data) else "train",
        "weights": specs, "weightsHash": checksum(packed),
    }
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("result.json", json.dumps(result, allow_nan=False))
        archive.writestr("weights.bin", packed)
    print(f"Saved {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, default=Path("forge-run.forge-result"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device.replace("auto", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a GPU runtime or train with the CPU.")
    print(f"Training on {device.upper()}", flush=True)
    run_job(args.job, args.output, device)


if __name__ == "__main__":
    main()
