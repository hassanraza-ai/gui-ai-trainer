# WebGPU training prototype

The prototype implements a fixed convolutional classifier with same-padded 3 × 3 convolution, ReLU, mean pooling, a dense head, stable softmax cross-entropy, and SGD. WGSL kernels compute forward activations, all parameter gradients, and weight updates. TensorFlow.js runs the same computation and inputs. The Python checker independently validates the initial gradients and loss before and after 20 updates with PyTorch autograd.

From the repository root, install development dependencies and the Playwright Chromium browser. Run `node scripts/webgpu/run.mjs webgpu-report.json` to probe the default adapter. Use `FORGE_WEBGPU_ADAPTER=software FORGE_WEBGPU_REQUIRED=1` to reproduce the SwiftShader test. With the CPU build of PyTorch installed, run `python scripts/webgpu/check_torch.py webgpu-report.json`. GitHub Actions runs both checks and saves the report.

## Local measurements

Eight deterministic 16 × 16 grayscale images, four filters, three classes, 55 trainable values, and 20 updates. Intel Core i5-4570 system, Linux, headless Chromium. Timings exclude pipeline creation and the initial gradient readback. They use one run per condition and include command submission and output synchronization.

| Run | WebGPU adapter | WGSL ms/step | TensorFlow.js CPU ms/step | TensorFlow.js WebGL ms/step |
| --- | --- | ---: | ---: | ---: |
| Default Chromium | Unavailable | — | 11.64 | 30.76 |
| Explicit SwiftShader | Software | 4.02 | 12.36 | 24.38 |
| Chromium with Vulkan requested | SwiftShader software fallback | 4.28 | 12.74 | 28.51 |

Both software runs had a maximum absolute parameter-gradient error of 2.98 × 10⁻⁸ against TensorFlow.js CPU. The WGSL loss fell from 1.13970718 to 1.10853633.

A December 2026 Vulkan probe enumerated the Intel HD Graphics 4600 through Mesa HasVK. Both Chromium launches reported a SwiftShader fallback adapter, including the launch limited to the HasVK driver. The largest gradient difference from TensorFlow.js CPU was 2.98 × 10⁻⁸.

The current evidence supports keeping TensorFlow.js as Forge's production training runtime. The fixed topology and software-only timings leave the roadmap decision on a native WebGPU engine open. Hardware measurements for larger models, peak memory, checkpoint recovery, and the browser matrix are still missing. [WebGPU adapter behavior](https://developer.mozilla.org/en-US/docs/Web/API/GPU/requestAdapter) · [WGSL specification](https://www.w3.org/TR/WGSL/)

