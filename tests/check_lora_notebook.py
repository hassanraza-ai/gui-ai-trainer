"""Execute the exported notebook and inspect the PEFT adapter it trained."""

import json
import sys
from pathlib import Path
from zipfile import ZipFile

from run_bridge_notebook import run_notebook


def check(notebook, job, result):
    run_notebook(notebook, job, result, "forge-lora-result.zip")
    from safetensors.numpy import load

    with ZipFile(job) as archive:
        original = json.loads(archive.read("job.json"))
    with ZipFile(result) as archive:
        assert set(archive.namelist()) == {"adapter_config.json", "adapter_model.safetensors", "metrics.json"}
        config = json.loads(archive.read("adapter_config.json"))
        metrics = json.loads(archive.read("metrics.json"))
        weights = load(archive.read("adapter_model.safetensors"))
    assert config["base_model_name_or_path"] == original["model"]
    assert config["peft_type"] == "LORA" and config["r"] == original["rank"]
    assert metrics["datasetHash"] == original["datasetHash"] and metrics["revision"] == original["revision"]
    assert metrics["device"] == "cpu" and len(metrics["losses"]) == original["steps"]
    assert metrics["trainCount"] == 2 and metrics["validationCount"] == 1
    assert any(weight.any() for name, weight in weights.items() if "lora_B" in name)
    print("The pinned SmolLM2 base trained nonzero LoRA adapter weights and recorded validation loss.")


if __name__ == "__main__":
    check(*(Path(argument).resolve() for argument in sys.argv[1:]))
