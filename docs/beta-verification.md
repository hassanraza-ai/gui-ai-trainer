# Forge beta verification

The browser baseline uses small trainable CNNs and MLPs. Six locally generated datasets exercise single-label images, multi-label images, audio classification, tabular classification, and tabular regression. The image editor also offers MobileNetV3-Small and EfficientNet-Lite0 as frozen ImageNet-1k feature extractors. The starter templates still use small CNNs and MLPs for quick, self-contained trials.

| Area | Verification |
| --- | --- |
| Image training | Chromium trains Shape sorter and restores the project and checkpoint after reload. Chrome also completed the 12-epoch default template in 26 seconds with software-rendered WebGL, reaching 83.3% validation accuracy on the synthetic dataset. |
| Tabular training | Chromium pauses an MLP run, reloads the editor, and resumes from a checkpoint with optimizer state. |
| Portable exports | Six original layer configurations and both transfer learning presets are compared to ONNX Runtime Web. CI checks the ONNX schema and executes the exported PyTorch packages. |
| Pretrained transfer learning | Pinned timm sources match the ONNX extractors in the backbone build. Chromium trains a MobileNetV3-Small head, exports an ONNX model, and predicts offline with the cached backbone. On an Intel Core i5-4570, the synthetic 72-image test took 5.9 seconds for MobileNetV3-Small and 11.5 seconds for EfficientNet-Lite0, including local asset loading and three training epochs. |
| Core workflow | Browser coverage includes image evaluation, model inference, test cases, a runnable static playground export, backup and restore, and offline inference. |
| Audio | Chromium captures a labeled clip from a simulated microphone, trains a sound classifier, runs live predictions, and restores an audio project backup. Browser and Python log-mel tensors match on the WAV fixture. |
| Compute Bridge | CI executes generated notebook cells using simulated Colab file controls, trains real PyTorch image and tabular jobs, and imports returned checkpoints into the browser. |
| Workspace | Browser coverage includes the command palette, CSV import, a ZIP with 500 labeled images, the landing page accessibility scan, and a small-screen layout. |

## Release follow-up

The hosted app uses the project’s GitHub Pages URL. A custom domain requires an owned domain and DNS change. Project import and export use schema version 1.0.0.

Desktop and mobile browser compatibility, webcam permissions on real hardware, and GPU performance vary by device. The full browser suite uses Chromium, with image-training smoke tests in CI for Firefox and WebKit. The 500-image ZIP import passed in local Chromium. Import latency and training performance still need measurement on the reference devices. The shipped training engine uses TensorFlow.js. See the [WebGPU prototype measurements](webgpu-spike.md) and [Compute Bridge workflows](../README.md#compute-bridge).

The production service worker serves COOP and COEP headers with cached Forge pages and assets. The first view can run before the worker takes control. Later navigations use the isolated shell without requiring a forced reload. Sign-in and team API routes go to the hosted service directly. [COOP and cross-origin isolation](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Cross-Origin-Opener-Policy)
