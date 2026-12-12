# Forge beta verification

The browser baseline uses small trainable CNNs and MLPs. Seven locally generated datasets cover single-label images, multi-label images, audio, text, and tabular classification or regression. The image editor also offers MobileNetV3-Small and EfficientNet-Lite0 as frozen ImageNet-1k feature extractors. The starter templates still use small CNNs and MLPs for quick, self-contained trials.

| Area | Verification |
| --- | --- |
| Image training | Chromium trains Shape sorter and restores the project and checkpoint after reload. Chrome also completed the 12-epoch default template in 26 seconds with software-rendered WebGL, reaching 83.3% validation accuracy on the synthetic dataset. |
| Model inspection | Chromium plots decision boundaries, measures permutation importance, inspects trained convolution kernels, and plots a tabular checkpoint’s validation loss landscape. |
| Classroom | A browser test imports a student result, saves a grade, restores it after reload, and downloads the gradebook. |
| Tabular training | Chromium pauses an MLP run, reloads the editor, and resumes from a checkpoint with optimizer state. |
| Browser LoRA | Chromium software WebGPU trains the TinyStories-1M output adapter, reduces validation loss, and restores the exported adapter for text generation. |
| Forge CLI | Node tests import JSONL and gzip-compressed Parquet, train tabular and image models, cross-validate without using held-out rows, and check ONNX export. Release publishing uses a mocked GitHub upload. A separate test pushes and recovers a 33 MiB backup using a local Git LFS remote. |
| Extensions and code nodes | Chromium verifies a curated importer and exporter, plus training and prediction with a sandboxed table transform restored from backup. The browser also trains with a version-pinned extension node and verifies that a checkpoint requires the installed release. Runtime tests cover network isolation and execution limits. |
| Portable exports | Six original layer configurations and both transfer learning presets are compared to ONNX Runtime Web. CI checks the ONNX schema and executes the exported PyTorch packages. |
| Pretrained transfer learning | Pinned timm sources match the ONNX extractors in the backbone build. Chromium trains a MobileNetV3-Small head, exports an ONNX model, and predicts offline with the cached backbone. On an Intel Core i5-4570, the synthetic 72-image test took 5.9 seconds for MobileNetV3-Small and 11.5 seconds for EfficientNet-Lite0, including local asset loading and three training epochs. |
| Core workflow | Browser coverage includes image evaluation, model inference, test cases, a runnable static playground export, backup and restore, and offline inference. |
| Audio | Chromium captures a labeled clip from a simulated microphone, trains a sound classifier, runs live predictions, and restores an audio project backup. Browser and Python log-mel tensors match on the WAV fixture. |
| Compute Bridge | CI executes Colab and Kaggle notebook cells with simulated file controls and mounts. Real CPU jobs return checkpoints to Forge for classification, regression, detection, segmentation, and pose. A browser fixture checks Hugging Face Jobs consent, private uploads, revision pinning, and reconnect. |
| Language models | CI trains a PEFT adapter on the pinned SmolLM2 base and converts the merged result to Q8_0 GGUF. |
| Spatial vision | Chromium trains and exports detection, segmentation, and single-subject pose checkpoints. The segmentation test also runs the exported static playground. |
| Hosted options | The optional team and marketplace build covers roles, quotas, shared settings, model architecture edits, spatial annotations, label and split review, run review links and comments, live recipe presence, catalog access, and installation. Service tests verify Stripe signature handling and the configured revenue split without making a payment. |
| Workspace | Browser coverage includes the command palette, dataset version history restored from backup, near-duplicate review, a ZIP with 500 labeled images, and the landing page accessibility scan. |

## Roadmap status

The public application includes the local editor, training and evaluation, exports, notebook Compute Bridge, Hugging Face integrations, the grid-world lab, and classroom assignments. The optional hosted build adds team workspaces and paid template listings. Its code and deployment files are in this repository. [Team deployment](team-workspaces.md) · [Marketplace deployment](marketplace.md)

Production SSO, Stripe Connect payments, and paid cloud GPU jobs need configured provider accounts and acceptance runs. The WebGPU prototype has not met the plan's real-hardware evidence gate. Browser WebGPU LoRA adapts the TinyStories output projection. Compute Bridge adapts SmolLM2 attention projections with PEFT. Team collaboration covers shared model architecture, training settings, and review of labels and splits. Members apply the review to their matching local examples. The registry supports declarative templates, signed tabular importers, run exporters, and version-pinned preprocessing nodes. Project-local code nodes support tabular preprocessing. The hosted editor shows which settings other members are editing. [Runtime comparison](webgpu-spike.md) · [Plugin API](extensions.md) · [Collaboration spike](collaboration-spike.md)

## Release follow-up

The hosted app uses the project’s GitHub Pages URL. A custom domain requires an owned domain and DNS change. Project import and export use schema version 1.0.0.

Desktop and mobile browser compatibility, webcam permissions on real hardware, and GPU performance vary by device. The full browser suite uses Chromium, with image-training smoke tests in CI for Firefox and WebKit. The 500-image ZIP import passed in local Chromium. Import latency and training performance still need measurement on the reference devices. The shipped training engine uses TensorFlow.js. See the [WebGPU prototype measurements](webgpu-spike.md) and [Compute Bridge workflows](../README.md#compute-bridge).

The nightly browser benchmark records cold workspace load, template setup, training time, per-epoch throughput, first prediction time, and sampled editor heap size for a three-epoch CPU run. The report includes the commit, browser, and machine details. The hosted runner can vary between runs. Measure timing regressions on a fixed device. [Benchmark workflow](../.github/workflows/benchmark.yml)

For a local benchmark, build Forge, install Chromium through Playwright, and run `FORGE_BENCHMARK=1 npm run test:e2e -- tests/benchmark.spec.ts`. The JSON report is written under `test-results/`.

The production service worker serves COOP and COEP headers with cached Forge pages and assets. The first view can run before the worker takes control. Later navigations use the isolated shell without requiring a forced reload. Sign-in and team API routes go to the hosted service directly. [COOP and cross-origin isolation](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Cross-Origin-Opener-Policy)
