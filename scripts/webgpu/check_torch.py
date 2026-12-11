"""Compare a WebGPU benchmark result and TensorFlow.js reference with PyTorch autograd."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
config = record["configuration"]
side, batch, filters, classes = [config[key] for key in ("side", "batch", "filters", "classes")]
images = torch.tensor(record["images"]).reshape(batch, 1, side, side)
labels = torch.tensor(record["labels"], dtype=torch.long)
packed = torch.tensor(record["weights"], requires_grad=True)
optimizer = torch.optim.SGD([packed], lr=config["rate"])


def objective():
    kernel = packed[:9 * filters].reshape(3, 3, 1, filters).permute(3, 2, 0, 1)
    bias = packed[9 * filters:10 * filters]
    head = packed[10 * filters:-classes].reshape(filters, classes)
    intercept = packed[-classes:]
    features = F.conv2d(images, kernel, bias, padding=1).relu().mean(dim=(2, 3))
    return F.cross_entropy(features @ head + intercept, labels)


first = objective()
first.backward()
for backend in ("cpu", "native"):
    result = record[backend]
    if "unavailable" not in result:
        torch.testing.assert_close(packed.grad, torch.tensor(result["gradients"]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(first.detach(), torch.tensor(result["loss"]), atol=1e-5, rtol=1e-5)
for _ in range(config["steps"]):
    optimizer.zero_grad(set_to_none=True)
    objective().backward()
    optimizer.step()
final = objective().detach()
for backend in ("cpu", "native"):
    if "unavailable" not in record[backend]:
        torch.testing.assert_close(final, torch.tensor(record[backend]["lastLoss"]), atol=1e-5, rtol=1e-5)
print(f"PyTorch parity passed. Initial loss {first.detach().item():.8f}, final loss {final.item():.8f}.")
