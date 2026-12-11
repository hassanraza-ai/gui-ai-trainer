"""Convert a Forge checkpoint package to an edge model and report its validation."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np

MAX_JOB_BYTES = 80 * 1024 * 1024
REQUIRED = {"edge.json", "manifest.json", "weights.safetensors"}
ANCILLARY = {"backbone.onnx", "minilm-v1.onnx", "minilm-v1-tokenizer.json", "backbone-LICENSE.txt",
             "backbone-NOTICE.txt", "minilm-LICENSE.txt", "minilm-NOTICE.txt", "forge_minilm.py", "forge_spectrum.py"}


def read_job(source, folder):
    with ZipFile(source) as archive:
        entries = archive.infolist()
        names = {item.filename for item in entries}
        if len(names) != len(entries) or not REQUIRED <= names or names - REQUIRED - ANCILLARY - {"convert_edge.py", "forge_model.py", "requirements.txt", "README.md"}:
            raise ValueError("Invalid Forge edge conversion package.")
        if sum(item.file_size for item in entries) > MAX_JOB_BYTES:
            raise ValueError("The conversion package exceeds 80 MB.")
        job = json.loads(archive.read("edge.json"))
        if job.get("version") != 1 or job.get("target") not in {"tflite", "coreml"}:
            raise ValueError("Unsupported Forge conversion version or target.")
        shape = job.get("shape")
        if not isinstance(shape, list) or not 1 <= len(shape) <= 3 or not all(type(side) is int and 1 <= side <= 2048 for side in shape):
            raise ValueError("Invalid edge model input shape.")
        if int(np.prod(shape)) > 2_000_000:
            raise ValueError("Edge model input exceeds the conversion budget.")
        if set(job.get("sha256", {})) != names & (REQUIRED - {"edge.json"} | ANCILLARY):
            raise ValueError("The conversion manifest does not describe all checkpoint files.")
        for name, digest in job["sha256"].items():
            content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"{name} failed its integrity check.")
            if name in {"manifest.json", "weights.safetensors"}:
                (folder / name).write_bytes(content)
        return job


def load_reference(folder):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location("forge_reference", Path(__file__).with_name("forge_model.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ForgeModel(folder).eval()


def probes(shape):
    shape = (1, *shape)
    return [
        np.zeros(shape, dtype=np.float32),
        np.random.default_rng(42).random(shape, dtype=np.float32),
        np.linspace(-0.5, 1, int(np.prod(shape)), dtype=np.float32).reshape(shape),
    ]


def to_tensorflow(folder, shape):
    import tensorflow as tf
    from safetensors.numpy import load_file

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    weights = {name: tf.constant(value) for name, value in load_file(str(folder / "weights.safetensors")).items()}

    def weight(name, key):
        prefix = f"{name}/{key}"
        if prefix in weights:
            return weights[prefix]
        match = next((stored for stored in weights if stored.startswith(prefix + "_")), None)
        if match is None:
            raise ValueError(f"The checkpoint is missing {prefix}.")
        return weights[match]

    def activate(x, activation):
        return {"linear": tf.identity, "relu": tf.nn.relu, "sigmoid": tf.nn.sigmoid, "tanh": tf.nn.tanh,
                "softmax": tf.nn.softmax}[activation](x)

    def forward(x):
        for layer in manifest["model"]["layers"]:
            if layer.get("disabled"):
                continue
            name = "layer_" + re.sub(r"[^a-zA-Z0-9]", "_", layer["id"])
            kind = layer["type"]
            if kind == "dense":
                x = tf.linalg.matmul(x, weight(name, "kernel")) + weight(name, "bias")
            elif kind in {"conv", "depthwise"}:
                conv = tf.nn.depthwise_conv2d if kind == "depthwise" else tf.nn.conv2d
                key = "depthwise_kernel" if kind == "depthwise" else "kernel"
                stride = layer["stride"]
                x = conv(x, weight(name, key), strides=[1, stride, stride, 1], padding="SAME") + weight(name, "bias")
            elif kind == "maxpool":
                x = tf.nn.max_pool2d(x, layer["size"], layer["size"], "VALID")
            elif kind == "avgpool":
                x = tf.nn.avg_pool2d(x, layer["size"], layer["size"], "VALID")
            elif kind == "gap":
                x = tf.reduce_mean(x, axis=[1, 2])
            elif kind == "flatten":
                x = tf.reshape(x, [1, -1])
            elif kind == "reshape":
                x = tf.reshape(x, [1, *layer["shape"]])
            elif kind == "batchnorm":
                x = tf.nn.batch_normalization(x, weight(name, "moving_mean"), weight(name, "moving_variance"),
                                               weight(name, "beta"), weight(name, "gamma"), 0.001)
            elif kind not in {"dropout", "activation"}:
                raise ValueError(f"Unsupported layer {kind}.")
            if "activation" in layer:
                x = activate(x, layer["activation"])
        x = activate(tf.linalg.matmul(x, weight("prediction", "kernel")) + weight("prediction", "bias"), manifest["activation"])
        if manifest["task"] in {"object-detection", "image-segmentation"}:
            x = tf.reshape(x, [1, -1])
        target = manifest["preprocessing"].get("target")
        return x * target["scale"] + target["mean"] if target else x

    return tf.function(forward, input_signature=[tf.TensorSpec([1, *shape], tf.float32, name="input")]).get_concrete_function()


def verify_arrays(actual, expected):
    if not np.isfinite(actual).all() or actual.shape != expected.shape:
        raise ValueError("The converted model returned a different output shape or non-finite values.")
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=5e-4)
    return float(np.max(np.abs(actual - expected)))


def convert_tflite(folder, job, cases, expected):
    import tensorflow as tf

    function = to_tensorflow(folder, job["shape"])
    converter = tf.lite.TFLiteConverter.from_concrete_functions([function])
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    result = converter.convert()
    model_file = folder / "model.tflite"
    model_file.write_bytes(result)
    interpreter = tf.lite.Interpreter(model_content=result, num_threads=1)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    errors = []
    for fixture, reference in zip(cases, expected):
        interpreter.set_tensor(input_index, fixture)
        interpreter.invoke()
        errors.append(verify_arrays(interpreter.get_tensor(output_index), reference))
    return model_file, {"runtime": "TensorFlow Lite", "probes": len(cases), "maxAbsoluteError": max(errors)}


def convert_coreml(folder, job, cases, expected, reference):
    import coremltools as ct
    import torch

    with torch.inference_mode():
        traced = torch.jit.trace(reference, torch.from_numpy(cases[0]))
    native = platform.system() == "Darwin"
    model = ct.convert(
        traced, source="pytorch", convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS15, compute_units=ct.ComputeUnit.CPU_ONLY,
        inputs=[ct.TensorType(name="model_input", shape=cases[0].shape)], outputs=[ct.TensorType(name="prediction")],
        skip_model_load=not native,
    )
    model.input_description["model_input"] = "Preprocessed Forge input with batch size 1."
    model.output_description["prediction"] = "Model output in the order described by manifest.json."
    model_file = folder / "model.mlpackage"
    model.save(str(model_file))
    description = model.get_spec().description
    if len(description.input) != 1 or len(description.output) != 1:
        raise ValueError("The Core ML package has unexpected inputs or outputs.")
    shape = list(description.input[0].type.multiArrayType.shape)
    if shape != [1, *job["shape"]]:
        raise ValueError("The Core ML package has an unexpected input shape.")
    report = {"runtime": "Core ML" if native else "Core ML specification", "probes": 0, "inputShape": shape}
    if native:
        errors = [verify_arrays(model.predict({"model_input": x})["prediction"], y) for x, y in zip(cases, expected)]
        report.update({"probes": len(cases), "maxAbsoluteError": max(errors)})
    return model_file, report


def run_conversion(source, output, target=None):
    import torch

    with tempfile.TemporaryDirectory() as root:
        folder = Path(root)
        job = read_job(source, folder)
        if target and job["target"] != target:
            raise ValueError("The conversion package target differs from the selected notebook.")
        reference = load_reference(folder)
        cases = probes(job["shape"])
        with torch.inference_mode():
            expected = [reference(torch.from_numpy(sample)).numpy() for sample in cases]
        if job["target"] == "tflite":
            model_file, check = convert_tflite(folder, job, cases, expected)
        else:
            model_file, check = convert_coreml(folder, job, cases, expected, reference)
        report = {"target": job["target"], "inputShape": [1, *job["shape"]], "outputShape": list(expected[0].shape),
                  "checkpointEpoch": job["checkpoint"], "validation": check}
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix="forge-edge-", suffix=".tmp", delete=False) as staging:
            result = Path(staging.name)
        try:
            with ZipFile(source) as original, ZipFile(result, "w", ZIP_STORED) as bundle:
                if model_file.is_file():
                    bundle.write(model_file, model_file.name)
                else:
                    for path in model_file.rglob("*"):
                        if path.is_file():
                            bundle.write(path, path.relative_to(folder).as_posix())
                for name in sorted({"manifest.json"} | (ANCILLARY & set(original.namelist()))):
                    bundle.writestr(name, original.read(name))
                bundle.writestr("validation.json", json.dumps(report, indent=2))
                bundle.writestr("README.md", job["instructions"] + "\n")
            result.replace(output)
        finally:
            result.unlink(missing_ok=True)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, default=Path("forge-edge-model.zip"))
    parser.add_argument("--target", choices=("tflite", "coreml"))
    args = parser.parse_args()
    run_conversion(args.job, args.output, args.target)
