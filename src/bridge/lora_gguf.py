"""Merge a Forge LoRA adapter into its pinned base and export a Q8_0 GGUF."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from shutil import copyfile, copyfileobj
from tarfile import open as open_tar
from urllib.request import urlopen
from zipfile import ZipFile

from peft import LoraConfig, PeftModel, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
CONVERTER = "a7a98e0fffed794396b3fbad4dcdbbc184963645"


def merge(source, output):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import torch

    torch.set_num_threads(1)
    if source.stat().st_size > 32 * 1024 ** 2:
        raise ValueError("The adapter archive exceeds 32 MB.")
    if output.exists():
        raise FileExistsError("Choose a new GGUF output file.")
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        adapter = folder / "adapter"
        adapter.mkdir()
        with ZipFile(source) as archive:
            def bounded(name, limit):
                if archive.getinfo(name).file_size > limit:
                    raise ValueError(f"{name} is too large.")
                return archive.read(name)

            metrics = json.loads(bounded("metrics.json", 128 * 1024))
            config = json.loads(bounded("adapter_config.json", 32 * 1024))
            rank = metrics.get("rank")
            if (metrics.get("format"), metrics.get("version"), metrics.get("model"), metrics.get("revision")) != (
                "forge-lora-result", 1, BASE, REVISION
            ) or type(rank) is not int or not 2 <= rank <= 32:
                raise ValueError("This archive was not produced for the pinned Forge base model.")
            if (config.get("base_model_name_or_path"), config.get("peft_type"), config.get("r")) != (BASE, "LORA", rank):
                raise ValueError("The adapter configuration does not match the run.")
            (adapter / "adapter_model.safetensors").write_bytes(bounded("adapter_model.safetensors", 30 * 1024 ** 2))

        LoraConfig(base_model_name_or_path=BASE, revision=REVISION, task_type=TaskType.CAUSAL_LM,
                   r=rank, lora_alpha=2 * rank, target_modules=["q_proj", "v_proj"], inference_mode=True).save_pretrained(adapter)
        from peft.utils.save_and_load import load_peft_weights
        weights = load_peft_weights(adapter, device="cpu")
        if not weights or not all(torch.isfinite(tensor).all() for tensor in weights.values()):
            raise ValueError("The adapter contains missing or non-finite weights.")
        base = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=torch.float32, use_safetensors=True, trust_remote_code=False)
        model = PeftModel.from_pretrained(base, adapter)
        merged = model.merge_and_unload(safe_merge=True)
        merged.config.use_cache = True
        merged_dir = folder / "merged"
        merged.save_pretrained(merged_dir, safe_serialization=True)
        AutoTokenizer.from_pretrained(BASE, revision=REVISION, trust_remote_code=False).save_pretrained(merged_dir)
        del weights, base, model, merged

        package = folder / "converter.tar.gz"
        with urlopen(f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{CONVERTER}", timeout=60) as response, package.open("wb") as target:
            copyfileobj(response, target)
        with open_tar(package) as archive:
            archive.extractall(folder, filter="data")
        converter = folder / f"llama.cpp-{CONVERTER}"
        artifact = folder / "model.gguf"
        subprocess.run([sys.executable, str(converter / "convert_hf_to_gguf.py"), str(merged_dir),
                        "--outtype", "q8_0", "--outfile", str(artifact)], check=True)
        with artifact.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise RuntimeError("The converter did not produce a GGUF file.")
        copyfile(artifact, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--output", type=Path, default=Path("forge-model-Q8_0.gguf"))
    args = parser.parse_args()
    merge(args.adapter, args.output)
