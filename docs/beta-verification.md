# Forge beta verification

The browser baseline uses small trainable CNNs and MLPs. Five locally generated datasets exercise single-label images, multi-label images, tabular classification, and tabular regression. The plan’s pretrained MobileNetV3 and EfficientNet options are still open, as are its larger device and thermal benchmarks.

| Area | Verification |
| --- | --- |
| Image training | Chromium trains Shape sorter and restores the project and checkpoint after reload. Chrome also completed the 12-epoch default template in 26 seconds with software-rendered WebGL, reaching 83.3% validation accuracy on the synthetic dataset. |
| Tabular training | Chromium pauses an MLP run, reloads the editor, and resumes from a checkpoint with optimizer state. |
| Portable exports | A TensorFlow.js reference is compared to ONNX Runtime Web on six model configurations. CI also checks the ONNX schema and executes the exported PyTorch packages. |
| Core workflow | Browser coverage includes image evaluation, model inference, test cases, a runnable static playground export, backup and restore, and offline inference. |
| Workspace | Browser coverage includes the command palette, CSV import, a ZIP with 500 labeled images, the landing page accessibility scan, and a small-screen layout. |

## Release follow-up

The hosted app uses the project’s GitHub Pages URL. A custom domain requires an owned domain and DNS change. Project import and export use schema version 1.0.0.

Desktop and mobile browser compatibility, webcam permissions on real hardware, and GPU performance vary by device. The full browser suite uses Chromium, with image-training smoke tests in CI for Firefox and WebKit. The 500-image ZIP import passed in local Chromium. Import latency and training performance still need measurement on the reference devices. The WebGPU autograd prototype, cross-origin isolation spike, pretrained transfer learning, and audio and LLM tracks remain roadmap work.
