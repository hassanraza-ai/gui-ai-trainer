# Forge — GUI AI Trainer

Forge is a local-first studio for building, training, evaluating, and exporting small machine-learning models in a browser.

**[Open Forge](https://hassanraza-ai.github.io/gui-ai-trainer/)** · **[Product and roadmap](PLAN.md)** · **[Release verification](docs/beta-verification.md)**

## Train a first model

1. Open **Shape sorter** for images or **Flower classifier** for CSV data. The templates generate examples locally.
2. Open **Train** and select **Train model**. The model runs in a dedicated worker. Loss, validation scores, and checkpoints appear by epoch.
3. Open **Evaluate** to inspect its predictions. Select **Evaluate test split** to evaluate the held-out examples.
4. Open **Play** and select **Try an example**, or provide your own input.
5. Open **Ship** to download ONNX, TensorFlow.js, or PyTorch files. Download a `.forja` backup to keep your dataset and checkpoints.

Forge supports single-label and multi-label image classification, tabular classification, and tabular regression. Select **New project** to start from your own images or CSV. With a folder import, the immediate parent folder names the label. Split locks preserve membership when you apply a new split. The Play view accepts camera frames and images or individual tabular values.

## Browser support

The training worker tries TensorFlow.js WebGL and falls back to CPU. Camera access and durable storage require a secure context such as HTTPS or localhost. The production site caches the editor and worker for offline use after the first successful load. Export backups for important projects because browser storage can be cleared or evicted.

## Development

Use Node.js 24 and npm. From this folder:

```bash
npm ci
npm run dev
```

Build, verify exported models, and run the browser tests:

```bash
npm run build
npm test
npx playwright install chromium
npm run test:e2e
```

The browser tests serve the built app from `/gui-ai-trainer/`, the same prefix used by GitHub Pages. Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to use an existing Chromium executable. CI runs image-training smoke tests on Firefox and WebKit and checks generated ONNX files with the Python checker and compares generated PyTorch output to the TensorFlow.js reference.

## License

Apache-2.0 for the application. The five demos generate synthetic examples and do not fetch third-party datasets. You control the rights to your own datasets and exports.
