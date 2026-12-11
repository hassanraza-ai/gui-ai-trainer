"""Run a Forge ONNX checkpoint with a task-specific Gradio interface."""

import json
import math
import os
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
PREP = MANIFEST["preprocessing"]
LABELS = MANIFEST["labels"]
OPTIONS = ort.SessionOptions()
OPTIONS.intra_op_num_threads = 1
OPTIONS.inter_op_num_threads = 1
SESSION = ort.InferenceSession(str(ROOT / "model.onnx"), sess_options=OPTIONS, providers=["CPUExecutionProvider"])
TEXT_ENCODER = None
if PREP["kind"] == "text":
    from forge_minilm import MiniLM

    TEXT_ENCODER = MiniLM(str(ROOT / "minilm-v1.onnx"), (ROOT / "minilm-v1-tokenizer.json").read_text(encoding="utf-8"))


def predict(x):
    values = SESSION.run(["prediction"], {"input": x.astype(np.float32, copy=False)})[0][0]
    if not np.isfinite(values).all():
        raise gr.Error("The model returned a non-finite prediction.")
    return values


def summarize(values):
    if MANIFEST["task"] == "tabular-regression":
        return float(values[0])
    return {name: float(confidence) for name, confidence in zip(LABELS, values)}


def image_input(image, size, crop):
    if image is None:
        raise gr.Error("Choose an image first.")
    image = ImageOps.exif_transpose(image).convert("RGBA")
    sample = ImageOps.fit(image, (size, size), Image.Resampling.BILINEAR) if crop else image.resize((size, size), Image.Resampling.BILINEAR)
    background = Image.new("RGBA", sample.size, (0, 0, 0, 255))
    background.alpha_composite(sample)
    return np.asarray(background.convert("RGB"), dtype=np.float32)[None] / 255


def image_prediction(image):
    return summarize(predict(image_input(image, PREP["size"], crop=True)))


def text_prediction(text):
    try:
        values = TEXT_ENCODER.encode(text or "")
    except ValueError as error:
        raise gr.Error(str(error)) from error
    return summarize(predict(values))


def audio_prediction(data):
    from forge_spectrum import RATE, log_mel

    if data is None:
        raise gr.Error("Upload or record an audio clip.")
    rate, wave = data
    if rate <= 0 or not len(wave):
        raise gr.Error("The audio clip is empty.")
    wave = wave[:rate]
    if np.issubdtype(wave.dtype, np.signedinteger):
        wave = wave.astype(np.float64) / (np.iinfo(wave.dtype).max + 1)
    elif np.issubdtype(wave.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(wave.dtype).max + 1) / 2
        wave = (wave.astype(np.float64) - midpoint) / midpoint
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != RATE:
        wave = np.interp(np.arange(math.ceil(len(wave) * RATE / rate)) * rate / RATE, np.arange(len(wave)), wave)
    features = log_mel(np.clip(wave[:RATE], -1, 1))
    return summarize(predict(features[None]))


def table_prediction(*values):
    encoded = []
    for feature, raw in zip(PREP["features"], values):
        if feature["kind"] == "number":
            scaled = (raw - feature["mean"]) / feature["scale"] if raw is not None and math.isfinite(raw) else 0
            encoded.append(max(-1e6, min(1e6, scaled)))
        else:
            categories = feature["values"]
            if feature.get("encoding") == "ordinal":
                encoded.append(categories.index(raw) + 1 if raw in categories else 0)
            else:
                encoded.extend(float(raw == category) for category in categories)
                encoded.append(float(raw not in categories))
    return summarize(predict(np.asarray([encoded], dtype=np.float32)))


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    area = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union else 0


def decode_boxes(logits, confidence, grid, anchors):
    fields = 5 + len(LABELS)
    values = 1 / (1 + np.exp(-np.clip(logits.reshape(grid * grid * anchors, fields), -70, 70)))
    candidates = []
    for index, value in enumerate(values):
        cell = index // anchors
        label = int(np.argmax(value[5:]))
        score = float(value[0] * value[5 + label])
        if score < confidence:
            continue
        cx = (value[1] + cell % grid) / grid
        cy = (value[2] + cell // grid) / grid
        width, height = value[3] ** 2, value[4] ** 2
        box = (max(0, cx - width / 2), max(0, cy - height / 2), min(1, cx + width / 2), min(1, cy + height / 2))
        if box[2] - box[0] >= 0.003 and box[3] - box[1] >= 0.003:
            candidates.append((score, label, box))
    kept = []
    for score, label, box in sorted(candidates, key=lambda item: item[0], reverse=True):
        if any(item[1] == label and overlap(item[2], box) > 0.5 for item in kept):
            continue
        kept.append((score, label, box))
        if len(kept) == 70:
            break
    return kept


def detection_prediction(image, confidence):
    values = predict(image_input(image, MANIFEST["detector"]["size"], crop=False))
    boxes = decode_boxes(values, confidence, MANIFEST["detector"]["grid"], MANIFEST["detector"]["anchors"])
    image = ImageOps.exif_transpose(image).convert("RGB")
    draw = ImageDraw.Draw(image)
    result = []
    for score, label, box in boxes:
        region = [float(value) for value in box]
        draw.rectangle([region[0] * image.width, region[1] * image.height, region[2] * image.width, region[3] * image.height],
                       outline=MANIFEST["colors"][label], width=max(2, image.width // 220))
        result.append({"label": LABELS[label], "confidence": score, "box": region})
    return image, result


def segmentation_prediction(image):
    settings = MANIFEST["segmentation"]
    grid = settings["grid"]
    count = len(LABELS) + 1
    values = predict(image_input(image, settings["size"], crop=False))
    mask = np.argmax(values.reshape(grid, grid, count), axis=-1)
    rgb = [(0, 0, 0, 0)] + [
        tuple(int(color.removeprefix("#")[i:i+2], 16) for i in (0, 2, 4)) + (145,)
        for color in MANIFEST["colors"]
    ]
    overlay = Image.fromarray(np.array(rgb, dtype=np.uint8)[mask], mode="RGBA")
    canvas = ImageOps.exif_transpose(image).convert("RGBA")
    canvas.alpha_composite(overlay.resize(canvas.size, Image.Resampling.NEAREST))
    return canvas.convert("RGB")


def pose_prediction(image):
    points = predict(image_input(image, MANIFEST["pose"]["size"], crop=False)).reshape(-1, 2)
    image = ImageOps.exif_transpose(image).convert("RGB")
    draw = ImageDraw.Draw(image)
    radius = max(3, min(image.size) // 85)
    coordinates = {}
    for label, color, (x, y) in zip(LABELS, MANIFEST["colors"], points):
        coordinates[label] = {"x": float(x), "y": float(y)}
        cx, cy = x * image.width, y * image.height
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=color, outline="black")
    return image, coordinates


def create_app():
    output = gr.Number(label="Prediction") if MANIFEST["task"] == "tabular-regression" else gr.Label(label="Prediction")
    kind = PREP["kind"]
    if kind == "detection":
        inputs = [gr.Image(type="pil", label="Image", sources=["upload", "webcam"]),
                  gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence")]
        function = detection_prediction
        output = [gr.Image(label="Detected objects"), gr.JSON(label="Boxes")]
    elif kind == "pose":
        function, inputs = pose_prediction, gr.Image(type="pil", label="Image", sources=["upload", "webcam"])
        output = [gr.Image(label="Predicted pose"), gr.JSON(label="Landmark coordinates")]
    elif kind == "segmentation":
        function, inputs = segmentation_prediction, gr.Image(type="pil", label="Image", sources=["upload", "webcam"])
        output = gr.Image(label="Segmentation mask")
    elif kind == "image":
        function, inputs = image_prediction, gr.Image(type="pil", label="Image", sources=["upload", "webcam"])
    elif kind == "text":
        function, inputs = text_prediction, gr.Textbox(label="Text to classify", lines=6, max_length=8000)
    elif kind == "audio":
        function, inputs = audio_prediction, gr.Audio(type="numpy", label="Audio clip", sources=["upload", "microphone"])
    else:
        function = table_prediction
        inputs = [
            gr.Number(label=feature["name"]) if feature["kind"] == "number" else
            gr.Dropdown(feature["values"], label=feature["name"], value=None)
            for feature in PREP["features"]
        ]
    return gr.Interface(fn=function, inputs=inputs, outputs=output, title=MANIFEST["title"], analytics_enabled=False,
                        api_name="predict", flagging_mode="never")


demo = create_app()
if __name__ == "__main__":
    demo.launch()
