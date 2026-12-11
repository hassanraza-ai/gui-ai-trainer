"""Fine-tune the pinned Forge language model with response-only LoRA loss."""

import argparse
import hashlib
import json
import math
import random
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def read_job(path):
    with ZipFile(path) as archive:
        def read(name, limit):
            if archive.getinfo(name).file_size > limit:
                raise ValueError(f"{name} exceeds the Forge job size limit.")
            return archive.read(name)

        job = json.loads(read("job.json", 8192))
        raw = read("dataset.jsonl", 4 * 1024 * 1024)
    if (job.get("format"), job.get("version"), job.get("model"), job.get("revision")) != ("forge-lora-job", 1, BASE, REVISION):
        raise ValueError("Unsupported Forge LoRA job.")
    if hashlib.sha256(raw).hexdigest() != job.get("datasetHash"):
        raise ValueError("The dataset does not match the job digest.")
    for key, low, high in [("rank", 2, 32), ("steps", 1, 2000), ("maxTokens", 64, 1024), ("seed", 0, 2147483600)]:
        if type(job.get(key)) is not int or not low <= job[key] <= high:
            raise ValueError(f"Invalid {key}.")
    rate = job.get("learningRate")
    if type(rate) not in (int, float) or not 1e-6 <= rate <= 0.01:
        raise ValueError("Invalid learning rate.")
    rows = [json.loads(line) for line in raw.splitlines()]
    if not 3 <= len(rows) <= 2500:
        raise ValueError("Provide 3 to 2,500 examples.")
    if any(
        row.get("split") not in ("train", "val")
        or any(not isinstance(row.get(key), str) or not row[key].strip() or len(row[key]) > 8000 for key in ("prompt", "completion"))
        for row in rows
    ):
        raise ValueError("Invalid training or validation example.")
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "val"]
    if len(train) < 2 or not 1 <= len(validation) <= 100:
        raise ValueError("Include at least two training examples and one to 100 validation examples.")
    if {row["prompt"] for row in train} & {row["prompt"] for row in validation}:
        raise ValueError("A prompt occurs in both training and validation.")
    return job, train, validation


def tokens_for(row, tokenizer, max_tokens):
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=True, add_generation_prompt=True,
    )
    response = tokenizer.encode(row["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(response) > max_tokens:
        raise ValueError("An example exceeds the token limit. Shorten it or increase Max tokens in Forge.")
    return prefix + response, [-100] * len(prefix) + response


def train(job_path, output, selected_device):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    job, train_rows, validation_rows = read_job(job_path)
    torch.set_num_threads(1)
    torch.manual_seed(job["seed"])
    device = "cuda" if selected_device == "auto" and torch.cuda.is_available() else "cpu" if selected_device == "auto" else selected_device
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, trust_remote_code=False)
    evaluate_rows = [tokens_for(row, tokenizer, job["maxTokens"]) for row in validation_rows]
    samples = [tokens_for(row, tokenizer, job["maxTokens"]) for row in train_rows]
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=dtype, use_safetensors=True, trust_remote_code=False)
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=job["rank"], lora_alpha=2 * job["rank"],
        target_modules=["q_proj", "v_proj"],
    )).to(device)
    model.config.use_cache = False
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=job["learningRate"])

    def loss_for(sample):
        ids, labels = sample
        return model(
            input_ids=torch.tensor([ids], device=device),
            labels=torch.tensor([labels], device=device),
            use_cache=False,
        ).loss

    def validation_loss():
        model.eval()
        total_loss = 0
        total_tokens = 0
        with torch.inference_mode():
            for sample in evaluate_rows:
                count = sum(label != -100 for label in sample[1])
                total_loss += float(loss_for(sample)) * count
                total_tokens += count
        average = total_loss / total_tokens
        if not math.isfinite(average):
            raise ValueError("Validation loss is not finite.")
        return average

    baseline = validation_loss()
    model.train()
    randomizer = random.Random(job["seed"])
    order = list(range(len(samples)))
    losses = []
    for step in range(job["steps"]):
        index = step % len(order)
        if index == 0:
            randomizer.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(samples[order[index]])
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite. Try reducing the learning rate.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == job["steps"]:
            print(f"Step {step + 1}/{job['steps']} · loss {losses[-1]:.4f}", flush=True)
    report = {
        "format": "forge-lora-result", "version": 1, "model": BASE, "revision": REVISION,
        "datasetHash": job["datasetHash"], "device": device,
        "steps": job["steps"], "rank": job["rank"], "seed": job["seed"],
        "trainCount": len(samples), "validationCount": len(evaluate_rows),
        "losses": losses, "baselineValidationLoss": baseline, "validationLoss": validation_loss(),
        "trainableParameters": sum(parameter.numel() for parameter in trainable),
    }
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder)
        model.save_pretrained(target, safe_serialization=True)
        with ZipFile(output, "w", ZIP_DEFLATED) as archive:
            for filename in ["adapter_config.json", "adapter_model.safetensors"]:
                archive.write(target / filename, filename)
            archive.writestr("metrics.json", json.dumps(report, indent=2, allow_nan=False))
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, default=Path("forge-lora-result.zip"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    train(args.job, args.output, args.device)
