# Forge — GUI AI Trainer

A browser-based, local-first studio for training small AI models — built like a game engine.

> **Vision:** assemble data, train a model on your own GPU, test it live, and ship it anywhere. No accounts, no uploads, no lock-in.

## Start here

**[Read the full product and technical plan →](PLAN.md)**

The plan covers:

- The "game engine for AI" thesis and UX model
- Competitive landscape and the gap Forge fills
- Personas, jobs-to-be-done, and the 10-minute onboarding path
- v1 scope and the model-support roadmap
- Architecture: React editor, Web Workers, TFJS/WebGPU training, OPFS storage, ONNX export
- GitHub Pages hosting constraints (1 GB site, 100 GB bandwidth, no custom headers) and workarounds
- Feasibility matrix, performance budgets, and the honest limits of browser training
- Security, privacy, licensing, testing, delivery plan, costs, metrics, and risks

## The short version

| Decision | Choice |
|---|---|
| Hosting | GitHub Pages (static PWA) + GitHub Actions |
| Frontend | React + TypeScript + Vite + Tailwind + React Flow |
| v1 training | TensorFlow.js (WebGL backend) |
| Inference / Play | ONNX Runtime Web + transformers.js |
| Storage | OPFS + IndexedDB + Cache API |
| v1 tasks | Image classification + tabular |
| Export | TFJS, ONNX, PyTorch |
| Heavy jobs | Optional Colab/Modal Compute Bridge |
| License | Apache-2.0 |

## Status

Draft v1.0 — December 2026. The next step is Phase 0: validate the training runtime and the ONNX round-trip with small technical spikes before building the editor shell.
