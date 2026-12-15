# Forge — A Game Engine for Training AI

**Product & Technical Plan**
Status: Draft v1.0 · Date: 11 December 2026 · Owner: Hassan Raza

> **One sentence:** Forge is a browser-based, local-first studio where anyone can assemble data, train a small AI model on their own GPU, test it in a live "Play" mode, and ship it anywhere — with the feel of a game engine and the honesty of a real ML tool.

---

## Table of contents

1. [Executive summary](#1-executive-summary)
2. [The idea: why "a game engine for AI"](#2-the-idea-why-a-game-engine-for-ai)
3. [Market and prior art](#3-market-and-prior-art)
4. [Users, personas, and jobs to be done](#4-users-personas-and-jobs-to-be-done)
5. [Scope: what v1 is and is not](#5-scope-what-v1-is-and-is-not)
6. [Product design and UX](#6-product-design-and-ux)
7. [Functional specification](#7-functional-specification)
8. [Technical architecture](#8-technical-architecture)
9. [Feasibility and model support matrix](#9-feasibility-and-model-support-matrix)
10. [Data model and file formats](#10-data-model-and-file-formats)
11. [Extensibility and APIs](#11-extensibility-and-apis)
12. [Security, privacy, and compliance](#12-security-privacy-and-compliance)
13. [Quality engineering](#13-quality-engineering)
14. [Delivery plan](#14-delivery-plan)
15. [Metrics and success criteria](#15-metrics-and-success-criteria)
16. [Risks and mitigations](#16-risks-and-mitigations)
17. [Open decisions](#17-open-decisions)
18. [Appendices](#18-appendices)

---

## 1. Executive summary

### 1.1 The problem

Training a custom AI model is still absurdly hard for the people who have the data. A teacher with 800 photos of leaves, a mechanic with 2,000 engine sounds, a game developer with a folder of sprites, or a clinic with a spreadsheet of measurements all face the same wall: install Python, learn PyTorch, rent a GPU, wire up a training loop, debug tensor shapes, evaluate the result, then figure out how to ship it. The tools that remove that wall are either too limited (Teachable Machine), too cloud-first and expensive (Roboflow, SageMaker Canvas), or too expert-oriented (KNIME, Azure ML Designer).

Meanwhile, the browser has quietly become a capable ML runtime. WebGPU ships in every major browser, `transformers.js` and ONNX Runtime Web run real models locally, and research projects have proven that backpropagation and small-model training can run in a tab. What is missing is not compute — it is a **creative tool**: a place where data, model, training, evaluation, and deployment live on one canvas, with the immediacy of a game engine.

### 1.2 The product

Forge is a static web application, hostable on GitHub Pages, that behaves like a game engine for ML:

- **Data Studio** — import images, audio, text, or tabular data; annotate; augment; split; and health-check your dataset.
- **Model Builder** — start from a "prefab" (template), edit layers and hyperparameters in an inspector, or drop down to a node graph. Live shape inference, parameter counts, memory estimates, and a "will this even fit?" warning.
- **Train** — one Play button. Training runs in a Web Worker on WebGPU or WebGL, with live loss curves, sample predictions, pause/resume, checkpoints, and plain-language diagnostics ("your model is overfitting — try more augmentation").
- **Evaluate** — confusion matrix, per-class metrics, error gallery, slice analysis, and side-by-side run comparison.
- **Play** — point your webcam, microphone, or a text box at the model and watch it react in real time. Save hard examples back into the dataset.
- **Ship** — export to TensorFlow.js, ONNX, PyTorch, TFLite, CoreML, or GGUF; publish a shareable demo; generate a model card.

Everything runs locally by default. No uploads, no accounts, no server bills. For jobs that exceed a laptop's memory, an optional **Compute Bridge** hands the same project to Google Colab, Kaggle, Modal, or Hugging Face Jobs and streams the result back.

### 1.3 The recommended build (TL;DR)

| Decision | Recommendation | Why |
|---|---|---|
| Hosting | GitHub Pages + GitHub Actions, static PWA | Free, fits the "hosted on my GitHub" goal, no server to maintain |
| Frontend | React + TypeScript + Vite, Tailwind, Radix/shadcn | Fast iteration, huge ecosystem, accessible primitives |
| Graph editor | React Flow (or XYFlow) | Mature node editor, custom nodes, minimap, keyboard support |
| Charts | uPlot (metrics) + D3/visx (confusion matrix, PR curves) | Fast live charts without React re-render overhead |
| State | Zustand + Immer, command-pattern undo/redo | Simple, testable, serializable |
| Storage | OPFS for blobs, IndexedDB for metadata, Cache API for models | Large binaries without base64 bloat; survives reloads |
| v1 training | TensorFlow.js with the WebGL backend | Only mainstream browser runtime with a proven `fit()` training API today |
| Inference / Play | ONNX Runtime Web + `transformers.js` | Best WebGPU inference coverage; used for previews and NLP |
| v1 tasks | Image classification (single/multi-label) + tabular | Highest value-to-difficulty ratio; transfer learning works well |
| Export | TFJS, ONNX, PyTorch script + weights | No lock-in; covers web, edge, and research |
| Optional compute | Colab notebook generation first, then Modal/HF Jobs | Free tier for users, no infra cost for us |
| Accounts | None in v1; projects are files | Privacy, simplicity, no backend |
| License | Apache-2.0 (code), CC-BY-4.0 (templates/docs) | Permissive, commercial-friendly, community-friendly |

**Team:** 3–4 FTE for a public beta in ~6 months (1 product designer, 2 frontend/ML engineers, 0.5 platform/DevOps, 0.5 QA/community). **Budget:** near-zero infra; domain and optional design assets only.

### 1.4 What success looks like

A first-time user opens the site, picks "Cats vs. Dogs" template, drags in 200 photos, clicks Train, watches the loss fall, points their webcam at a cat, and exports an ONNX file — **in under ten minutes, without creating an account or uploading a single byte.**

That is the demo. Everything in this plan serves that moment.

### 1.5 The honest constraints

This plan does **not** promise training GPT-scale models in a tab. Browser memory, WebGPU buffer limits, and the absence of multi-GPU interconnects make that impossible. The realistic promise is:

- **Pretraining:** no.
- **Fine-tuning / transfer learning of small models (thousands to low millions of parameters):** yes, comfortably.
- **Fine-tuning models up to ~100–200M parameters with LoRA on a strong laptop:** possible but slow; better on the Compute Bridge.
- **Inference of quantized models up to a few billion parameters:** yes, in the browser, but that is a different product surface.

Positioning must be explicit about this, or users will arrive expecting ChatGPT and leave disappointed.

---

## 2. The idea: why "a game engine for AI"

### 2.1 The analogy

Game engines succeeded because they turned a pile of code, assets, and math into a **loop**: author → preview → iterate → build. Unity and Unreal are not popular because they have a scene graph; they are popular because a designer can change a value, press Play, and see the result immediately.

ML tooling has the opposite shape today: notebooks, scripts, and cloud dashboards, with minutes-to-hours between an idea and a result. Forge borrows the engine metaphor literally:

| Game engine concept | Forge equivalent |
|---|---|
| Scene / level | Project workspace |
| Hierarchy panel | Pipeline outliner (data → model → training → deploy) |
| Inspector | Hyperparameter and layer inspector |
| Viewport | Data viewer / live prediction preview |
| Play mode | Train / Evaluate / Infer mode |
| Asset browser | Dataset and model zoo |
| Prefab | Template (e.g., "Image classifier", "Keyword spotter") |
| Build settings | Export targets (TFJS, ONNX, TFLite, GGUF) |
| Console | Logs, metrics, diagnostics, job queue |
| Undo/redo, autosave | Same |
| Plugin / marketplace | Custom nodes, importers, exporters, templates |
| Hot reload | Live preview while editing the model or augmentation |
| "Cook" / "bake" | Train and package the model |

### 2.2 Three pillars

1. **Visual authoring.** A user should be able to build a real pipeline without writing code, and see the consequences of every change immediately.
2. **Instant play.** Training and inference happen locally, so the feedback loop is seconds, not round trips. The webcam/mic preview is the "game feel."
3. **Build and ship.** A model that cannot leave the tool is a toy. Every project has a one-click path to a portable artifact and a shareable demo.

### 2.3 Product principles

1. **Local-first, private by default.** Training data stays on the device unless the user explicitly chooses a cloud compute path.
2. **No-code first, code optional.** The GUI covers 90% of users; a "Show code" / "Eject to Python" path covers the rest without locking them in.
3. **Progressive disclosure.** A first-time user sees three buttons. An expert can open the graph, the layer stack, the optimizer, and the raw config.
4. **Deterministic and reproducible.** Seeds, dataset hashes, and run manifests so a result can be recreated.
5. **No lock-in.** Open project format, open model formats, open-source core.
6. **Small models, real results.** Optimize for "a model that works on my data," not "a foundation model."
7. **Explain, don't just compute.** Every metric, warning, and error should teach something.
8. **Fast beats clever.** If a feature makes the first ten minutes slower, it belongs behind a disclosure.

### 2.4 Positioning statement

> **For makers and domain experts who have data but not an ML team, Forge is a browser studio that turns raw examples into a working, exportable AI model in minutes. Unlike cloud training platforms, Forge runs on your own machine, keeps your data private, and never locks your model into a proprietary format.**

### 2.5 Working name

"GUI AI Trainer" is descriptive but not a brand. Candidate names to evaluate: **Forge**, **Foundry**, **Loom**, **TrainCraft**, **Model Mill**, **Playtrain**, **Kiln**. Recommendation: **Forge** (short, evokes building, works as a verb: "forge a model"). Check trademark and domain before committing.

---

## 3. Market and prior art

### 3.1 Landscape

| Product | What it does | Strengths | Gaps / lessons for Forge |
|---|---|---|---|
| **Google Teachable Machine** | Train image, audio, pose classifiers from examples in the browser | Instant, delightful, zero setup, exports TFJS | Only classification; little control; no evaluation depth; no real deployment workflow. Lesson: simplicity is the moat. |
| **Lobe (Microsoft)** | Desktop no-code image classifier | Beautiful onboarding, local training | Discontinued; limited tasks; no export ecosystem. Lesson: a pretty demo without a workflow has weak retention. |
| **Roboflow** | Dataset annotation, training, deployment for vision | Best-in-class annotation, dataset health, export formats, community datasets | Cloud-first, paid tiers, account required. Lesson: data tooling is the real moat. |
| **Ultralytics HUB** | YOLO training and deployment | Strong model family, one-click train, GPU marketplace | YOLO-only, AGPL/commercial licensing complexity. Lesson: vertical focus wins, but licensing can limit adoption. |
| **Hugging Face AutoTrain / Spaces** | Cloud fine-tuning and demos | Model hub, credibility, free CPU Spaces | Form-based, queue-based, not local; limited visual authoring. Lesson: integrate with the hub rather than compete. |
| **SageMaker Canvas / Azure ML Designer / Vertex AI** | Enterprise visual ML | Governance, scale, integrations | Heavy, expensive, expert-oriented, cloud lock-in. Lesson: node graphs work, but only with progressive disclosure. |
| **KNIME / Orange / RapidMiner** | Desktop visual data science | Mature node ecosystems, reproducibility | Desktop install, dated UX, not browser-native. Lesson: dataflow is a proven mental model. |
| **ComfyUI** | Node graph for diffusion models | Explosive community, shareable workflows, local-first | Steep learning curve, no training focus, fragile custom nodes. Lesson: shareable graphs can go viral; guard quality. |
| **TensorFlow Playground** | Educational neural net visualization | Instantly understandable, live decision boundary | Toy datasets only. Lesson: live visualization is magic. |
| **Sequence Toy / Piston** | Train tiny language models in the browser | Proves WebGPU training is possible; great education | Slow, experimental, narrow. Lesson: set expectations and scope. |
| **Label Studio / CVAT** | Open-source annotation | Strong labeling features, self-hosted | Not a training studio. Lesson: support their formats; don't rebuild annotation from scratch. |
| **Weights & Biases / Comet / MLflow** | Experiment tracking | Best-in-class tracking | Not for beginners; server/account. Lesson: export run manifests; optionally integrate. |
| **Gradio / Streamlit** | Demo apps for models | Fast to build, familiar to ML folks | Not training tools. Lesson: generate a Gradio/HF Space as an export target. |
| **RunPod / Modal / Replicate** | GPU compute | Cheap, elastic | Not a UX. Lesson: be the front end; use them as the back end. |

### 3.2 The gap

No mainstream product combines all five of these:

1. **End-to-end loop** — data → train → evaluate → play → ship, in one place.
2. **Game-engine UX** — inspector, prefabs, Play mode, build targets.
3. **Local-first privacy** — no upload, no account.
4. **Real export** — open formats, no lock-in.
5. **Progressive depth** — approachable for a teacher, deep enough for a prototyper.

Teachable Machine has 1 and 3 partially, but not 2, 4, or 5. Roboflow has 1 and 4, but is cloud-first. ComfyUI has 2 and 3, but not training or evaluation. Forge's wedge is the combination.

### 3.3 Demand signals

- **Browser AI is mainstream.** WebGPU is shipped by Chrome/Edge, Safari 26, and Firefox (Windows since 141; macOS Apple Silicon since 145+). `transformers.js` reports millions of monthly downloads.
- **Privacy is a buying reason.** Local inference and local training avoid data-processing agreements, upload latency, and cloud costs.
- **The "no-code" wave is real but unsatisfied.** Teachable Machine proved demand for simple training; Lobe's shutdown left a gap; Roboflow's pricing pushes hobbyists away.
- **Education is under-served.** Teachers want a safe, no-account sandbox; browser-based training is ideal for classrooms with Chromebooks.
- **The creator economy wants custom models.** Indie game devs, streamers, and makers want a model trained on their own assets, not a generic API.

### 3.4 Lessons from failures

- **Don't boil the ocean.** Lobe tried to be a general no-code ML platform and struggled to retain users. Start with one task that produces a "wow" in five minutes.
- **Don't hide the compute.** Users forgive slow training if the UI explains why and offers a faster path. They do not forgive a spinner with no estimate.
- **Don't fake "training."** Prompt engineering or retrieval dressed up as fine-tuning destroys trust. If it is a linear probe, say so.
- **Don't require an account for the first win.** Every gate before the first trained model costs conversion.
- **Don't ship a graph editor without templates.** An empty canvas is a threat, not an invitation.

---

## 4. Users, personas, and jobs to be done

### 4.1 Primary persona — "Maya the Maker"

- **Who:** Indie game developer / creative coder, 25–40, comfortable with tools but not with Python environments.
- **Data:** A folder of sprites, screenshots, or gameplay clips; maybe 200–2,000 examples.
- **Goal:** A small model that recognizes a gesture, a sprite, or a sound in her game.
- **Pain:** Installing CUDA, finding a tutorial that isn't stale, paying for a cloud GPU, exporting to a format her engine can load.
- **Success:** A working ONNX/TFJS model and a demo she can drop into her project in an afternoon.
- **Quote:** "I don't want to become an ML engineer. I want a model that works."

### 4.2 Secondary personas

| Persona | Context | Primary need | What Forge gives them |
|---|---|---|---|
| **Sam the Student** | Adult learner (18+) at university or in continuing education, Chromebook or lab PC | Learn how training works, no install | Guided lessons, live curves, activation maps, exportable notebooks |
| **Dr. Reyes the Domain Expert** | Clinic / farm / workshop, has labeled data | A private classifier without sending data to the cloud | Local training, PII warnings, model card, ONNX export |
| **Priya the Prototyper** | ML-adjacent engineer, rapid experiments | Fast baseline before writing PyTorch | Visual pipeline, hyperparameter search, "eject to Python" |
| **The Classroom Teacher** | 30 students, shared devices, no accounts | Safe, reproducible assignments | Assignment links, sample datasets, no upload, reset button |
| **The Team Lead** | Small product team | Shared templates and review | Project files in Git, model comparison, model cards |

### 4.3 Jobs to be done

1. "When I have a folder of examples, I want to know if a model can learn them, so I can decide whether to invest."
2. "When my model is wrong, I want to see which examples it fails on, so I can fix the data instead of guessing."
3. "When my model is good enough, I want to put it in my app, so I can ship."
4. "When I change a hyperparameter, I want to see the effect immediately, so I can build intuition."
5. "When I share my work, I want the other person to reproduce it exactly, so we can collaborate."
6. "When my data is sensitive, I want proof it stayed on my machine."

### 4.4 User journeys

**First 10 minutes (the activation path):**

1. Land on the page → see a 20-second loop of a webcam classifier reacting live.
2. Click "Try it" → a template loads with 40 sample images already in the Data Studio.
3. Click "Train" → a progress bar with epoch, loss, and a live prediction grid.
4. Training finishes in ~60 seconds → "Play" opens with the webcam; the model reacts.
5. "Make it yours" → replace the sample images with their own; retrain.
6. "Ship" → download ONNX or copy an embed snippet.

**First real project (first hour):**

1. Create a project from "Image classifier" prefab.
2. Import 300 images; the health check flags 12 duplicates and 3 corrupt files.
3. Label two classes; the class balance chart warns about 80/20 imbalance.
4. Choose MobileNetV3-Small transfer learning; the memory estimate says "fits in 420 MB."
5. Train; the overfit detector suggests stronger augmentation at epoch 8.
6. Evaluate; the error gallery shows background bias; add 30 hard negatives.
7. Retrain; accuracy improves; export ONNX and a model card.

**Sharing:**

1. Click "Share" → get a link with the project recipe (no data) or download a `.forja` bundle with data.
2. Recipient opens the link, sees the exact config, and can retrain on their own data.
3. Optional: push the project to a GitHub repo; commits become checkpoints; a PR becomes a proposed experiment.

### 4.5 Anti-personas

- **Foundation-model researchers** training on clusters. Forge is not a replacement for PyTorch/HF Trainer.
- **Production serving teams** needing autoscaling, GPUs, and SLAs. Forge exports the model; it does not serve it at scale.
- **Large labeling operations** with 100 annotators and QA workflows. Forge supports light annotation; heavy labeling belongs in Label Studio/CVAT.
- **Users who want a hosted API.** Forge is a studio, not an inference API.

---

## 5. Scope: what v1 is and is not

### 5.1 v1 (public beta) — MoSCoW

**Must have**

- Project create/open/save/export/import; autosave; undo/redo.
- Data Studio: import images (drag-drop, folder, zip, webcam), classify single-label and multi-label, train/val/test split, basic augmentation, dataset health checks.
- Model Builder: 6–8 templates (MLP, small CNN, MobileNetV3 transfer, EfficientNet-Lite transfer, MobileNet-UNet segmentation later), layer stack editor, hyperparameters, shape/param/memory estimate.
- Training: TFJS WebGL backend, live metrics, pause/resume, early stopping, checkpoint to IndexedDB, resume after reload, sample prediction grid.
- Evaluation: accuracy, precision/recall/F1, confusion matrix, top-k, error gallery, per-class breakdown, confidence histogram.
- Play: webcam, drag-drop image, saved test cases; top-3 predictions with confidence.
- Export: TFJS, ONNX, PyTorch script + weights, model card (Markdown).
- Share: project file download/import; shareable recipe link (no data).
- Landing page, docs, 5 guided templates, keyboard shortcuts, dark/light theme.
- Deploy to GitHub Pages via Actions; works offline after first load (PWA).

**Should have**

- Tabular data (CSV) classification/regression with an MLP.
- Audio classification from spectrograms (WAV/MP3, record from mic).
- Grad-CAM explanations for image models.
- Run comparison (two runs side by side).
- "Eject to Python" export with a runnable training script.
- Compute Bridge: generate a Colab notebook preloaded with the project config and data export.

**Could have**

- Object detection (fine-tune a small detector) — likely v1.1.
- Segmentation — v1.1/v2.
- Text classification via embeddings + head — v1.1.
- AutoML (random search) — v1.1.
- GitHub project sync — v2.
- Plugin API — v2.

**Won't have (v1)**

- LLM pretraining or full fine-tuning.
- Video generation, diffusion training, RL.
- Real-time collaboration.
- Hosted inference API.
- Mobile authoring (mobile can view/play; editing is desktop-first).
- Accounts, cloud storage, teams.

### 5.2 Task support roadmap

| Task | v1 | v1.1 | v2 | v3 | Notes |
|---|---|---|---|---|---|
| Image classification (single/multi-label) | ✅ | | | | Transfer learning from MobileNetV3 / EfficientNet-Lite |
| Tabular classification/regression | ✅ | | | | MLP + preprocessing; no gradient boosting in v1 |
| Audio classification | | ✅ | | | Log-mel spectrogram + small CNN |
| Keyword spotting | | ✅ | | | Streaming inference in Play |
| Object detection | | ✅ | | | Fine-tune a small detector; annotation UI |
| Semantic segmentation | | | ✅ | | MobileNet-UNet; polygon/mask annotation |
| Pose estimation | | | ✅ | | Transfer from MoveNet-like backbone |
| Text classification | | ✅ | | | Embeddings + trainable head; optional small transformer fine-tune |
| Text generation / small LM LoRA | | | | ✅ | Requires WebGPU engine or Compute Bridge |
| Embeddings / retrieval | | | ✅ | | Inference-only; export embeddings |
| Reinforcement learning | | | | ✅ | Grid-world / gym-like environments; separate module |
| Diffusion / image generation | | | | | Out of scope; export to ComfyUI instead |

### 5.3 Model size guidance

These are the numbers the product should communicate in the UI, not hide:

| Model class | Params | Training in browser? | Typical memory | Notes |
|---|---|---|---|---|
| Tabular MLP | 1K–1M | ✅ Easy | <100 MB | CPU/WASM fine |
| Small CNN from scratch | 10K–2M | ✅ Easy | 100–400 MB | Great for 28–128px images |
| MobileNetV3-Small transfer | ~2.5M | ✅ Recommended | 300–600 MB | Default image template |
| MobileNetV3-Large transfer | ~5.4M | ✅ Good | 500 MB–1 GB | Better accuracy, slower |
| EfficientNet-Lite0 transfer | ~4.7M | ✅ Good | 500 MB–1 GB | Strong accuracy/size trade-off |
| ResNet-18 fine-tune | ~11M | ⚠️ Possible | 1–2 GB | Desktop only |
| ViT-Small fine-tune | ~22M | ⚠️ Tight | 2–4 GB | Prefer Compute Bridge |
| DistilBERT fine-tune | ~66M | ⚠️ LoRA/head only | 2–4 GB | Use frozen embeddings + head in v1 |
| GPT-2 Small (124M) full fine-tune | 124M | ❌ No | >6 GB + optimizer | Not a browser job |
| 135M transformer training (Piston benchmark) | 135M | ⚠️ Research demo | ~16 GB unified memory | ~90 tokens/s on an M1 Pro; not a product promise |
| Quantized LLM inference (1–4B) | 1–4B | ✅ Inference only | 1–4 GB | `transformers.js`/WebLLM; different use case |

**Rule of thumb:** training memory is roughly **4–6×** the parameter memory for full fine-tuning with Adam (weights + gradients + two moment estimates + activations), and much less for LoRA or frozen-backbone transfer learning. The UI should show this estimate before the user clicks Train.

### 5.4 Explicit non-goals

- Beat PyTorch on training throughput.
- Train a model larger than the device's memory.
- Replace a production MLOps platform.
- Serve models to millions of users.
- Be a general data-labeling platform.
- Support every model architecture on day one.

---

## 6. Product design and UX

### 6.1 The editor shell

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Forge   Project: Leaf Classifier ▾     [Design] [Data] [Train] [Play] [Ship]│
│                                              ● WebGPU · 1.2 GB free · Saved  │
├───────────────┬──────────────────────────────────────────────┬───────────────┤
│  OUTLINER     │                 CANVAS                       │  INSPECTOR    │
│               │                                              │               │
│  ▾ Data       │   ┌─────────┐    ┌─────────┐    ┌─────────┐  │  Model        │
│    Images 842 │   │ Images  │───▶│ Augment │───▶│ Split   │  │  MobileNetV3  │
│    Labels 2   │   └─────────┘    └─────────┘    └────┬────┘  │  ───────────  │
│  ▾ Model      │                                      │       │  Epochs   20  │
│    MobileNet  │        ┌─────────┐    ┌─────────┐    │       │  Batch    32  │
│    Head       │        │ Evaluate│◀───│  Train  │◀───┘       │  LR    0.001  │
│  ▾ Runs       │        └─────────┘    └─────────┘            │  Dropout 0.2  │
│    run-004 ✅ │                                              │  ───────────  │
│    run-003    │   Params 2.5M · Memory ~480 MB · Fits ✅     │  [Train ▶]    │
├───────────────┴──────────────────────────────────────────────┴───────────────┤
│  CONSOLE   epoch 12/20 · loss 0.31 · val_loss 0.38 · acc 0.91 · 14 it/s      │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Layout rules**

- Left panel: 240–280px, collapsible; project outliner, not a file tree.
- Right panel: 300–360px, collapsible; context-sensitive inspector.
- Center: the active mode's canvas (pipeline graph, data grid, training dashboard, play viewport).
- Bottom: 120–200px, resizable; console/metrics; never covers the primary action.
- Top bar: project, mode tabs, compute status, save state, share/export.
- Command palette (`Ctrl/Cmd+K`): every action searchable.
- Keyboard-first: space = play/pause training; `R` = run; `1–5` = modes; `?` = shortcuts.

### 6.2 Modes

| Mode | Purpose | Primary action |
|---|---|---|
| **Design** | Assemble the pipeline and model | Drag nodes / edit layers |
| **Data** | Import, label, inspect, split | Add examples / fix labels |
| **Train** | Configure and run training | Play/pause; watch metrics |
| **Evaluate** | Understand quality and failures | Inspect errors; compare runs |
| **Play** | Try the model live | Point camera / speak / type |
| **Ship** | Export and publish | Download / copy embed / publish |

Modes are not pages; state persists. Switching to Play while training is allowed (uses the latest checkpoint). This is the "editor + play mode" feel.

### 6.3 The pipeline graph

The graph is the expert view; the layer stack is the beginner view. Both edit the same intermediate representation (IR).

**Node types and ports**

- `Dataset` → `Dataset`
- `Transform` (resize, normalize, augment) → `Dataset`
- `Split` → `Train/Val/Test`
- `Model` → `Model`
- `Loss` → `Loss`
- `Optimizer` → `Optimizer`
- `Trainer` → `Run`
- `Evaluator` → `Metrics`
- `Exporter` → `Artifact`
- `Playground` → `Demo`

**Rules**

- Typed ports (color-coded); invalid connections are rejected with a plain-language reason.
- Every node shows a one-line summary and a status dot (ok / warning / error).
- Shape inference runs on every edit; errors appear on the node and in the console.
- Nodes can be collapsed into a **prefab** (a reusable subgraph).
- The graph auto-lays out from templates; users can rearrange.
- A "simple mode" toggle hides the graph and shows a vertical wizard: Data → Model → Train → Evaluate → Ship.

### 6.4 Inspector design

The inspector is where the game-engine feel lives. Every control should answer "what happens if I change this?"

- **Live shape inference:** changing `units` updates the output shape and parameter count instantly.
- **Memory meter:** a bar showing estimated training memory vs. device budget; turns amber at 80%, red at 100%.
- **Speed estimate:** "~45 s/epoch on this device" based on a 10-batch calibration run.
- **Inline explanations:** a `?` next to every hyperparameter with a one-sentence explanation and a "try this" suggestion.
- **Presets:** "Fast", "Balanced", "Accurate" buttons that set a coherent group of values.
- **Diff preview:** hovering a preset shows what will change.
- **Locked advanced settings** behind "Advanced" to avoid overwhelm.

### 6.5 Onboarding

1. **Hero demo:** a looping 15-second video/GIF of a webcam classifier reacting. No text-heavy hero.
2. **Three entry points:** "Classify images", "Classify sounds", "Predict from a spreadsheet".
3. **Sample data included:** each template ships with 40–100 small, licensed examples so the first Train works before the user imports anything.
4. **Guided tour:** 5 steps, dismissible, persisted. Highlights: Data, Model, Train, Play, Ship.
5. **First-run checklist:** "Add data (done) → Train (done) → Try it (done) → Export (next)".
6. **Empty states with agency:** "Drag 20+ images here" + a "Use sample images" button, never a blank canvas.
7. **No sign-up wall.** Ever, in v1.

### 6.6 Error and empty-state UX

- **Plain language first, stack trace behind "Details".**
- **Actionable errors:** "Your images are 4032×3024; Forge will resize them to 224×224. This is fine, but may take ~20 s." Not "OOM."
- **Recovery:** "Training ran out of memory. Try batch size 16, or use the Compute Bridge." Buttons for both.
- **Dataset errors:** show the exact file, a thumbnail, and a fix action (remove, relabel, exclude).
- **Network errors:** "Model download failed. Retry / use a smaller model." Cache-aware.
- **Crash safety:** autosave every change; on reload, offer "Restore unsaved project."

### 6.7 Accessibility (WCAG 2.2 AA)

- Full keyboard navigation for the graph (arrow keys move selection, Enter opens, `Tab` cycles ports).
- Screen-reader labels for every control; live regions for training status and errors.
- Color-blind-safe palette for classes and charts; never rely on color alone.
- Reduced-motion mode; no autoplay video with sound.
- Minimum 4.5:1 contrast in both themes.
- Resizable text up to 200% without layout breakage.
- Captions/transcripts for tutorial videos.

### 6.8 Mobile and tablet

- **v1:** view/play works on mobile; authoring is desktop-first with a clear "best on desktop" notice.
- **v2:** responsive Data Studio (capture from camera, quick labeling) and Play.
- Training on mobile is capped to tiny tabular/MLP models; WebGPU mobile support is improving but memory is tight.

### 6.9 Design language

- **Dark editor by default**, light theme available; high-contrast option.
- **Editor chrome:** neutral grays, one accent color (e.g., amber/orange for "forge"), semantic colors for success/warning/error.
- **Typography:** a clean sans (Inter/Geist) for UI; a mono (JetBrains Mono) for logs and code.
- **Motion:** 120–200ms ease-out for panels; progress animations for training; no gratuitous confetti (maybe a subtle "model ready" pulse).
- **Sound:** off by default; optional subtle cues for train complete/error. Respect `prefers-reduced-motion` and mute.

---

## 7. Functional specification

### 7.1 Project and workspace

- Create from template or blank; name, description, task type, icon/color.
- Autosave (debounced 1s) to OPFS/IndexedDB; visible save state.
- Undo/redo (command pattern, 100 steps); history panel.
- Duplicate, archive, delete (with confirm).
- Export `.forja` bundle (zip: `project.json`, `assets/`, `runs/`, `README.md`).
- Import `.forja`; validate schema version; migrate if needed.
- Recent projects on the home screen; "clear all local data" in settings.
- Storage usage meter; "free up space" (delete old runs/checkpoints).

### 7.2 Data Studio

**Import**

- Drag-drop files/folders; zip; multi-select.
- Webcam capture (single or burst); microphone recording.
- Paste image from clipboard.
- URL import (CORS-permitted); HF Datasets/Kaggle import later.
- CSV/JSONL for tabular/text; WAV/MP3/OGG for audio.
- Folder-name-as-label convention; CSV label mapping.
- Duplicate detection via SHA-256 + perceptual hash (images).
- Supported formats: JPEG, PNG, WebP, GIF (first frame), BMP; WAV, MP3, OGG, FLAC; CSV, TSV, JSONL, Parquet (v1.1); TXT.

**Annotate**

- Single-label and multi-label classification (keyboard shortcuts 1–9).
- Bounding boxes (v1.1): draw, resize, snap, copy across frames, class hotkeys.
- Polygon/mask (v2): brush, fill, SAM-assisted (optional).
- Keypoints (v2).
- Audio: clip-level labels; segment labeling later.
- Text: classification labels; NER later.
- Bulk actions: assign label, delete, move to split, exclude.
- Review queue: uncertain predictions first (active learning).
- Label schema editor: classes, colors, hotkeys, description.

**Dataset health**

- Class balance chart; warning if >3:1 imbalance.
- Duplicates/near-duplicates (pHash) with side-by-side compare.
- Corrupt/unreadable files; wrong extensions; zero-byte.
- Resolution/aspect-ratio distribution; extreme outliers.
- Label noise heuristic: conflicting near-duplicates.
- Leakage check: near-duplicates across train/test.
- PII warning: faces/plates/text detection (optional, lightweight).
- "Fix" actions inline (remove, relabel, reassign split).

**Splits**

- Random, stratified, grouped (by metadata/folder), temporal.
- Default 70/15/15; show counts per class.
- Lock test set; "test set used 3 times" warning to prevent overfitting.
- Cross-validation (v1.1) for small datasets.

**Augmentation**

- Image: random crop, resize, flip, rotate, color jitter, grayscale, blur, cutout, mixup (advanced).
- Audio: time shift, gain, noise, spec-augment.
- Tabular: missing-value imputation, normalization, categorical encoding (not augmentation).
- Text: synonym replacement / back-translation (v2; needs a model).
- Preview grid: show 9 augmented variants before training.
- Per-class augmentation strength; disable for val/test.

**Versioning**

- Dataset snapshot with content hash; "v1, v2…".
- Diff between snapshots (added/removed/relabeled).
- Runs pin the dataset hash; reproducibility.

### 7.3 Model Builder

**Templates (prefabs)**

| Template | Backbone | Use case | Default epochs |
|---|---|---|---|
| Tabular MLP | Dense layers | CSV classification/regression | 50 |
| Tiny CNN | 3 conv blocks | Small images, fast demos | 20 |
| Image classifier (transfer) | MobileNetV3-Small | Default image template | 15 |
| Image classifier (accurate) | EfficientNet-Lite0 | Better accuracy | 20 |
| Multi-label classifier | MobileNetV3-Small + sigmoid | Tags, attributes | 15 |
| Audio classifier | Log-mel + CNN | Sound events | 30 |
| Text classifier | MiniLM embeddings + head | Sentiment/topic | 30 |
| Detector (v1.1) | Small YOLO-style / RF-DETR-nano | Bounding boxes | 30 |
| Segmenter (v2) | MobileNet-UNet | Masks | 30 |

**Layer stack editor**

- Add/remove/reorder layers; duplicate; disable.
- Supported layers: Input, Dense, Conv2D, DepthwiseConv2D, BatchNorm, ReLU/GeLU/SiLU, MaxPool, AvgPool, GlobalAvgPool, Dropout, Flatten, Reshape, Concatenate, Add, Attention (v2), Embedding (v2), LSTM/GRU (v2).
- Shape inference after every change; error badges.
- Parameter count, FLOPs estimate, memory estimate.
- "Freeze/unfreeze" backbone layers for transfer learning.
- Initialization: pretrained (if available), random, from checkpoint.
- Regularization: dropout, weight decay, label smoothing.
- Advanced: mixed precision (where supported), gradient clipping, gradient accumulation.

**Hyperparameters**

- Optimizer: SGD, Adam, AdamW, RMSProp.
- Learning rate, schedule (constant, cosine, step, warmup), weight decay.
- Batch size (with memory guard), epochs, early stopping patience.
- Loss: categorical cross-entropy, binary cross-entropy, MSE, MAE, focal (v1.1).
- Metrics by task.
- Seed; deterministic toggle (with a caveat about GPU nondeterminism).
- Data order: shuffle, class balancing.

**AutoML (v1.1)**

- Random/grid search over 8–20 configs; early stopping; budget in minutes.
- Search space: lr, dropout, width multiplier, augmentation strength, freeze depth.
- Runs in the background; results table; "apply best config."
- Honest time estimate; pause/cancel.

**Code view**

- Read-only generated Python (PyTorch or Keras) matching the current model.
- "Eject to Python" downloads a runnable script + weights + data manifest.
- v2: two-way sync is explicitly out of scope; one-way export avoids a source-of-truth nightmare.

### 7.4 Training

**Runtime**

- Training in a dedicated Web Worker; UI stays at 60fps.
- Backend selection: WebGPU → WebGL2 → WASM SIMD → WASM (with a visible badge).
- Device calibration: run 10 batches to estimate step time and memory; show ETA.
- Batch prefetch and augmentation in a data worker; transfer via `ArrayBuffer`/`SharedArrayBuffer`.
- Mixed precision where the backend supports it; fall back to fp32.
- Gradient accumulation for large effective batch sizes on small memory.

**Controls**

- Train / pause / resume / stop; "stop and keep best checkpoint."
- Step-by-step debug mode (advanced).
- Learning-rate finder (v1.1): sweep and plot loss vs. lr.
- "Train for N minutes" budget mode (for classrooms).
- Run name, notes, tags.

**Live feedback**

- Loss and accuracy curves (train/val) with smoothing toggle.
- Learning rate curve; throughput (samples/s); memory usage.
- Sample prediction grid: 9 fixed validation examples with predicted vs. true labels, updating each epoch.
- Confusion matrix preview (updates every N batches).
- Augmentation preview toggle.
- Console log with timestamps; filter by level.

**Checkpoints and resume**

- Save every epoch (configurable) to IndexedDB; keep the best 3 by val loss.
- Save optimizer state when the backend supports it.
- Resume after tab close/reload; warn if the backend/device changed.
- "Fork run" from a checkpoint with new hyperparameters.

**Diagnostics (the differentiator)**

- **Overfitting:** train loss ↓, val loss ↑ for N epochs → suggest augmentation, dropout, early stopping, more data.
- **Underfitting:** both losses high → suggest more capacity, longer training, higher lr.
- **Learning rate too high:** loss spikes/NaN → suggest lower lr, gradient clipping.
- **Learning rate too low:** loss decreases painfully slowly → suggest higher lr.
- **Class imbalance:** per-class recall gap → suggest class weights, resampling, more data.
- **Label noise:** high-confidence errors that look mislabeled → surface in error gallery.
- **Leakage:** near-duplicate train/test images → block training with a warning.
- **Dead ReLUs / saturated activations:** activation histogram (advanced).
- **Data drift (Play):** confidence distribution shift vs. validation (v2).

**Resource safety**

- Memory guard: estimate before start; abort gracefully if allocation fails.
- Tab visibility: pause or throttle when hidden (configurable).
- Battery/thermal: warn on low battery; reduce batch size if the device throttles.
- WebGPU device loss: catch, recreate device, resume from checkpoint.

### 7.5 Evaluation

**Classification metrics**

- Accuracy, balanced accuracy, precision, recall, F1 (macro/micro/weighted), top-k.
- Per-class table with support; sortable.
- Confusion matrix (absolute/normalized), click a cell to see examples.
- Confidence histogram; calibration curve (reliability diagram); ECE.
- Threshold tuning for binary/multi-label (precision-recall trade-off).
- Error gallery: highest-loss, lowest-confidence, most-confident-wrong.

**Detection (v1.1)**

- mAP@0.5, mAP@0.5:0.95, per-class AP, precision/recall at confidence threshold.
- IoU distribution; missed/extra boxes gallery.
- Visual overlay with adjustable confidence/NMS.

**Segmentation (v2)**

- IoU, Dice, pixel accuracy, per-class IoU.
- Mask overlay; boundary error gallery.

**Audio**

- Accuracy, F1, confusion; per-class; confusion by background noise (metadata).
- Waveform + spectrogram with predicted label overlay.

**Tabular**

- Accuracy/F1 or MAE/RMSE/R²; residual plot; prediction vs. actual.
- Feature importance (permutation) for the trained MLP.

**Analysis tools**

- Slice by metadata (e.g., device, lighting, location) to find weak spots.
- Compare two runs: metric deltas, per-class deltas, error overlap.
- "Test set used N times" counter; holdout discipline.
- Export evaluation report (HTML/PDF via print) + CSV/JSON.

### 7.6 Play

- **Inputs:** webcam, upload/drag-drop image, microphone, text box, CSV row.
- **Outputs:** top-k labels with confidence bars; bounding boxes/masks overlay; audio class timeline.
- **Live stats:** inference latency, FPS, backend (WebGPU/WASM).
- **Explanations:** Grad-CAM heatmap toggle for image models (v1.1).
- **Test cases:** save current input + expected label; "Run all" regression suite; diff between model versions.
- **Active learning:** "Add to dataset" with the predicted label pre-filled; "Add as hard negative"; retrain loop.
- **Demo mode:** full-screen, hides editor chrome, optional title/instructions; good for classrooms and kiosks.
- **Share:** record a short screen capture (MediaRecorder) or export a GIF of the demo.

### 7.7 Ship

**Export formats**

| Format | Target | v1 | Notes |
|---|---|---|---|
| TensorFlow.js (`model.json` + weights) | Web | ✅ | Native for the v1 runtime |
| ONNX | Universal / edge / server | ✅ | Generate graph + weights from the IR; validate with `onnx.checker` in CI |
| PyTorch script + `.safetensors`/`.npz` | Research / fine-tuning | ✅ | Generated code mirrors the IR; weights exported as tensors |
| TFLite | Android / microcontrollers | v1.1 | Via Compute Bridge (TensorFlow converter) |
| CoreML | Apple | v1.1 | Via Compute Bridge (`coremltools`) |
| GGUF | llama.cpp / local LLM | v2 | LoRA merge + quantization via Compute Bridge |
| JSON/CSV | Tabular | ✅ | For simple models / inspection |
| Gradio app | HF Spaces | v1.1 | Generated `app.py` + model + requirements |

**Publish**

- **Static demo page:** a self-contained HTML + model files, deployable to GitHub Pages/Netlify Drop/Cloudflare Pages.
- **Embed snippet:** `<model-playground src="model.json" task="image-classification">` web component.
- **HF Hub:** push model + model card (user token, device flow; token kept in memory).
- **GitHub Release:** upload model artifact via fine-grained PAT.
- **Model card:** generated Markdown with intended use, data summary, metrics, limitations, license, carbon estimate (optional), and a "how to reproduce" section.
- **License gate:** warn if the base model or dataset license is unknown or non-commercial.

**Reproducibility bundle**

- `project.json`, dataset manifest (hashes, not necessarily data), environment (browser, backend, versions), seed, metrics, model card.
- One-click "Export reproducibility bundle" for papers/blogs.

### 7.8 Sharing and collaboration

**v1**

- Share a **recipe** (config only, no data) via compressed URL or JSON file.
- Share a **bundle** (`.forja` with data) via file download.
- Optional: publish a read-only demo to GitHub Pages.

**v2**

- GitHub repo sync: `project.json` + assets (Git LFS) + runs; commits = checkpoints; PRs = experiments.
- Comments on runs; review links.
- HF Dataset/Model linking.

**v3**

- Real-time multiplayer (Yjs + WebRTC or PartyKit), presence, cursors, roles.
- Team workspaces, quotas, SSO (commercial).

### 7.9 Templates and marketplace

- **Templates:** task + sample data + model + training config + lesson.
- **Datasets:** small, licensed sample datasets; link to HF/Kaggle for larger ones.
- **Plugins (v2):** custom nodes, importers, exporters, themes.
- **Curation:** every marketplace item has a license, author, version, security review, and a "works with" badge.
- **Revenue share (later):** 80/20 creator/platform; only after the core is stable.

### 7.10 Education layer

- **Guided lessons:** "Your first classifier" (5 min), "Why does my model overfit?" (10 min), "Data leakage" (5 min), "How a convolution sees" (10 min).
- **Explainers:** inline glossary; hover any term for a one-sentence definition.
- **Visualizations:** decision boundary (2D tabular), activation maps, filter kernels, loss landscape (advanced), confusion matrix.
- **Classroom mode:** assignment link with a fixed seed and dataset; student exports a result bundle; no accounts.
- **Teacher dashboard (v2):** collect bundles, compare, grade.

---

## 8. Technical architecture

### 8.1 High-level diagram

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          Browser (static PWA, GitHub Pages)                  │
│                                                                              │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌─────────┐ │
│  │  Editor UI │  │ Data Studio│  │  Evaluate  │  │    Play    │  │  Ship   │ │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘  └────┬────┘ │
│        └───────────────┴───────────────┴───────────────┴──────────────┘      │
│                         Project Store (Zustand + Immer)                      │
│                                      │                                       │
│        ┌─────────────────────────────┼─────────────────────────────┐         │
│        ▼                             ▼                             ▼         │
│  ┌──────────────┐            ┌──────────────┐            ┌──────────────┐    │
│  │ Data Worker  │            │ Train Worker │            │ Infer Worker │    │
│  │ decode/aug   │            │ TFJS/WebGPU  │            │ ORT/transform│    │
│  └──────┬───────┘            └──────┬───────┘            └──────┬───────┘    │
│         │                           │                           │            │
│         ▼                           ▼                           ▼            │
│  OPFS / IndexedDB            WebGL2 / WebGPU              WebGPU / WASM      │
└──────────────────────────────────────────────────────────────────────────────┘
          │ optional                                      │ optional
          ▼                                               ▼
  GitHub API / HF Hub                            Compute Bridge
  (projects, models, demos)                      (Colab / Kaggle / Modal / HF Jobs)
```

### 8.2 Frontend stack

| Concern | Choice | Rationale |
|---|---|---|
| Framework | React 19 + TypeScript | Ecosystem, hiring, familiarity |
| Build | Vite | Fast HMR, static output, simple GitHub Pages base path |
| Styling | Tailwind CSS + CSS variables | Fast iteration, theming |
| Components | Radix UI primitives + shadcn/ui | Accessible, unstyled, customizable |
| Graph | React Flow (XYFlow) | Node/edge editing, minimap, custom nodes, keyboard |
| State | Zustand + Immer | Small, serializable, no provider hell |
| Undo/redo | Command pattern with patches | Predictable, testable |
| Charts | uPlot (time series), visx/D3 (matrix, PR) | Performance + flexibility |
| Code editor | CodeMirror 6 | Lighter than Monaco, good mobile support |
| Icons | Lucide | Consistent, tree-shakeable |
| i18n | `i18next` + ICU messages | English first, RTL-ready |
| PWA | Workbox | Offline shell, cache models |
| Testing | Vitest, Playwright, axe | Unit, E2E, accessibility |
| Package manager | pnpm | Fast, strict, lockfile |

### 8.3 Compute layer

This is the highest-risk part of the plan, so it gets an explicit abstraction and a staged strategy.

**`TrainBackend` interface**

```ts
export type BackendId = 'tfjs-webgl' | 'tfjs-webgpu' | 'webgpu-native' | 'wasm';

export interface BackendCapabilities {
  id: BackendId;
  supportsTraining: boolean;
  supportsInference: boolean;
  supportsF16: boolean;
  supportsConvolution: boolean;
  supportsAttention: boolean;
  maxBufferBytes: number;
  maxStorageBindingBytes: number;
  estimatedThroughput: 'slow' | 'medium' | 'fast';
}

export interface TrainBackend {
  readonly id: BackendId;
  capabilities(): Promise<BackendCapabilities>;
  compile(spec: ModelSpec): Promise<CompiledModel>;
  train(
    model: CompiledModel,
    data: DatasetHandle,
    config: TrainConfig,
    callbacks: TrainCallbacks
  ): Promise<TrainResult>;
  evaluate(model: CompiledModel, data: DatasetHandle): Promise<EvalResult>;
  predict(model: CompiledModel, batch: TensorBatch): Promise<Prediction[]>;
  export(model: CompiledModel, format: ExportFormat): Promise<Blob>;
  dispose(): void;
}
```

**Staged runtime strategy**

1. **v1 — TFJS + WebGL.**
   - `@tensorflow/tfjs` with `tf.setBackend('webgl')` for training.
   - Why: it is the only mainstream browser library with a proven, documented `model.fit()` training path, `tf.data` pipelines, and transfer learning from pretrained MobileNet/EfficientNet.
   - Caveat: TFJS's WebGPU backend explicitly says training support is "maybe" and focuses on inference. Do not build the training promise on it.
   - Use `tfjs-backend-wasm` as a CPU fallback for tabular/small models.

2. **v1 inference — ONNX Runtime Web + `transformers.js`.**
   - ONNX Runtime Web (`wasm`/`webgpu`) for exported models and pretrained vision models.
   - `transformers.js` for NLP embeddings and text classification heads.
   - Separate inference worker so Play never blocks the editor.

3. **v2 — native WebGPU training engine.**
   - Build a small autograd engine on WGSL compute shaders for the supported layer set (conv, matmul, batchnorm, activations, softmax, losses).
   - Precedents: `webgpu-torch` (PyTorch-like autograd), Piston (graph execution, lazy tensors, manual memory management), Burn/CubeCL (Rust → WebGPU/WASM with autodiff and fusion).
   - Why build: TFJS WebGL is aging, WebGPU is the future, and a native engine gives control over memory, mixed precision, and kernel fusion.
   - Why wait: it is 2–4× the engineering effort of the v1 trainer and needs a kernel test suite against PyTorch references.
   - Recommended path: prototype in Phase 0; ship only if it beats TFJS WebGL on the target device matrix for the v1 tasks.

4. **v2/v3 — Burn (Rust → WASM + WebGPU).**
   - Burn supports WebGPU and WASM backends with autodiff and kernel fusion.
   - Constraint: models are statically typed Rust; a fully dynamic GUI model builder is awkward.
   - Best use: precompiled, parameterized architecture families (e.g., "MobileNetV3-Small with a variable head") shipped as WASM modules, not arbitrary user graphs.

5. **Always — Compute Bridge.**
   - Generate a Colab/Kaggle notebook or a Modal/HF Jobs script from the project IR.
   - Export data as a zip/parquet to the user's Google Drive/HF dataset, or upload with explicit consent.
   - Stream logs/metrics back via a polling endpoint or file download.
   - This is how Forge stays honest for jobs that exceed the browser.

**Fallback ladder**

```
WebGPU (training/inference)
  → WebGL2 (training/inference)
    → WASM SIMD + threads (training/inference)
      → WASM SIMD (single-thread)
        → CPU JS (tiny models only)
```

The UI always shows the active backend and explains the trade-off.

### 8.4 Worker architecture

| Worker | Responsibility | Communication |
|---|---|---|
| **UI thread** | React, graph, inspector, charts | Commands to workers via `postMessage`/Comlink |
| **Data worker** | Decode images/audio, resize, augment, tokenize, batch | Transferable `ArrayBuffer`s; `SharedArrayBuffer` for zero-copy when cross-origin isolated |
| **Train worker** | Model compile, `fit`, metrics, checkpoints | Streams metrics via `MessageChannel`; never touches DOM |
| **Infer worker** | ONNX/transformers.js sessions, webcam frames | `OffscreenCanvas` for preprocessing; results to UI |
| **Export worker** | ONNX serialization, weight packing, zip | Blob URLs to UI |

**Rules**

- No model tensors on the UI thread.
- Training callbacks are throttled (e.g., 10 Hz) to avoid React re-render storms.
- Use `Transferable` for large buffers; avoid structured-clone copies.
- `SharedArrayBuffer` requires cross-origin isolation (COOP/COEP); see §8.9.

### 8.5 Data pipeline

**Images**

- Decode with `createImageBitmap` (off-main-thread where supported).
- Resize/crop on `OffscreenCanvas`; batch augmentation on WebGL/WebGPU where possible.
- Normalize to the backbone's expected mean/std.
- Cache decoded thumbnails (256px) in OPFS for fast grids; keep originals for training.

**Audio**

- Decode with `AudioContext.decodeAudioData`; resample to 16 kHz mono.
- Compute log-mel spectrograms in a worker (JS or WASM).
- Store waveform + spectrogram cache; augment waveform before spectrogram.
- Record via `MediaRecorder`; convert to 16-bit PCM WAV.

**Video**

- Use `WebCodecs` (`VideoDecoder`) to extract frames at a target FPS; fall back to `<video>` + canvas.
- Cap clip length/duration; warn about memory.

**Text**

- Tokenize with `@huggingface/tokenizers` (WASM) or a small custom tokenizer.
- For classification: frozen MiniLM embeddings + trainable head (fast, small).
- For LoRA (v3): tokenize, pack sequences, train adapters; export safetensors.

**Tabular**

- Parse CSV with PapaParse; Parquet with `hyparquet` (v1.1).
- Infer types; handle missing values; one-hot/ordinal encode; standardize.
- Store a preprocessing manifest so inference applies the same transforms.

### 8.6 Storage

```
OPFS root/
  projects/<projectId>/
    project.json
    assets/<sha256>.<ext>
    thumbnails/<sha256>.webp
    runs/<runId>/
      metrics.jsonl
      config.json
      checkpoints/<epoch>/
      artifacts/
    exports/
  models/<modelId>/            # downloaded pretrained weights
  cache/                       # decoded samples, spectrograms
```

- **OPFS:** large immutable blobs (images, audio, weights). Use sync access handles in workers for speed.
- **IndexedDB:** metadata, project index, run summaries, settings. Use Dexie.
- **Cache API:** HTTP-cached model files and WASM binaries; service worker for offline.
- **Quota:** call `navigator.storage.estimate()`; show usage; request `navigator.storage.persist()`; warn before eviction-prone states.
- **Eviction:** never rely on OPFS as the only copy; prompt export/backup; "your browser may clear this" notice.
- **Compression:** store images as original bytes; thumbnails as WebP; checkpoints as binary; avoid base64.

### 8.7 Project schema (v1)

```json
{
  "schemaVersion": "1.0.0",
  "id": "prj_01J8Z3K4",
  "name": "Leaf Classifier",
  "createdAt": "2026-12-11T09:00:00Z",
  "updatedAt": "2026-12-11T09:42:00Z",
  "task": "image-classification",
  "labels": [
    { "id": "healthy", "name": "Healthy", "color": "#22c55e" },
    { "id": "rust", "name": "Rust", "color": "#f97316" }
  ],
  "datasets": [
    {
      "id": "ds_01",
      "name": "Leaf photos",
      "hash": "sha256:...",
      "items": 842,
      "splits": { "train": 590, "val": 126, "test": 126 },
      "storage": "opfs",
      "manifest": "assets/ds_01.jsonl"
    }
  ],
  "graph": {
    "nodes": [
      { "id": "data", "type": "dataset", "datasetId": "ds_01" },
      { "id": "aug", "type": "augment", "config": { "flip": true, "crop": 0.1 } },
      { "id": "model", "type": "model", "template": "mobilenetv3-small", "head": "dense:2" },
      { "id": "train", "type": "trainer", "config": { "epochs": 15, "batchSize": 32, "lr": 0.001 } }
    ],
    "edges": [
      { "from": "data", "to": "aug" },
      { "from": "aug", "to": "model" },
      { "from": "model", "to": "train" }
    ]
  },
  "runs": [
    {
      "id": "run_004",
      "status": "completed",
      "startedAt": "2026-12-11T09:20:00Z",
      "metrics": { "valAccuracy": 0.94, "valLoss": 0.21 },
      "datasetHash": "sha256:...",
      "backend": "tfjs-webgl",
      "seed": 42
    }
  ],
  "settings": {
    "theme": "dark",
    "telemetry": false,
    "backend": "auto"
  }
}
```

**Schema rules**

- Semver; migrations run on import; never silently drop fields.
- All IDs are stable; all hashes are content hashes.
- Paths are relative to the project root; no absolute paths.
- Sensitive data is never in `project.json` (only hashes/manifests).
- Unknown fields are preserved on round-trip.

### 8.8 Export pipeline

The model **IR is the source of truth**, not TFJS. This avoids being trapped by a single runtime and makes ONNX export possible.

```
ModelSpec (TS types)
   ├─ TFJS builder → tf.LayersModel → model.json + weights.bin
   ├─ ONNX serializer → graph protobuf + tensors → .onnx
   ├─ PyTorch codegen → model.py + weights.safetensors
   ├─ TFLite (remote) → .tflite
   ├─ CoreML (remote) → .mlpackage
   └─ GGUF (remote, LLM) → .gguf
```

**ONNX export details**

- Implement serializers for the supported op set: Dense/MatMul+Add, Conv, DepthwiseConv, BatchNorm, ReLU/Sigmoid/Tanh/Softmax, MaxPool/AvgPool, GlobalAveragePool, Reshape, Flatten, Concat, Add, Dropout (identity at inference).
- Validate with `onnx.checker` and a golden-output test in CI (run the ONNX model in `onnxruntime-web` and compare logits to TFJS within tolerance).
- Store input/output names, dynamic batch axis, and preprocessing metadata in ONNX metadata properties.
- Fuse BatchNorm into Conv where possible for smaller/faster graphs.

**PyTorch export**

- Generate a `model.py` with matching module definitions and a `load_weights.py`.
- Export weights as `.safetensors` (preferred) or `.npz`.
- Include `requirements.txt`, `train.py` (optional), and a `README.md`.
- Test the generated code in CI by loading the weights and comparing outputs.

### 8.9 Hosting on GitHub Pages

**What works**

- Static SPA built with Vite; `base: '/<repo>/'` for project pages.
- GitHub Actions workflow builds and deploys on push to `main`.
- Custom domain via `CNAME`; HTTPS automatic.
- PWA service worker for offline shell and cached models.
- Model weights on a CDN (HF Hub, jsDelivr, GitHub Releases) to stay under limits.

**Limits to design around**

| Limit | Value | Design response |
|---|---|---|
| Published site size | 1 GB | Keep app + sample assets small; host weights elsewhere |
| Bandwidth | ~100 GB/month soft | CDN for weights; cache aggressively; no giant sample datasets |
| Builds | 10/hour soft (branch builds) | Use Actions deployment; don't rely on Jekyll builds |
| Deploy timeout | 10 minutes | Pre-build; no heavy model conversion in the Pages job |
| Custom headers | Not supported | Use `coi-serviceworker` for COOP/COEP; meta CSP; Cloudflare proxy if full headers are needed |
| Commercial use | GitHub Pages is not for commercial SaaS | If monetized, host the app on Cloudflare Pages/Vercel; keep Pages for docs/demo |

**Cross-origin isolation (COOP/COEP)**

- Needed for `SharedArrayBuffer`, multi-threaded WASM (ONNX Runtime Web threads), and some WebGPU/WASM optimizations.
- GitHub Pages cannot set `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy`.
- Workaround: [`coi-serviceworker`](https://github.com/gzuidhof/coi-serviceworker) — a service worker that injects the headers and reloads once. Must be served from the same origin, HTTPS/localhost.
- Caveat: first load reloads; some third-party embeds may break under COEP. Test.
- Alternative: put Cloudflare in front of GitHub Pages and set headers at the edge; or host on Cloudflare Pages (supports `_headers`).

**GitHub-native versioning (v2)**

- A project can be a repo: `project.json`, `assets/` (LFS), `runs/` (artifacts via Releases).
- Commits = checkpoints; branches = experiments; PRs = proposed changes.
- GitHub Actions can run CPU-only smoke tests and export validation; GPU training stays local or on the Compute Bridge.
- OAuth requires a tiny token-exchange service (Cloudflare Worker) because GitHub's OAuth token exchange needs a client secret. Keep it minimal and stateless.

### 8.10 Compute Bridge (optional)

**Why**

- Browser memory is the hard ceiling. A user with 5,000 images and a 22M-parameter model will hit it.
- A cloud GPU turns a 40-minute browser job into a 3-minute job.
- It also unlocks TFLite/CoreML/GGUF conversion, which needs Python tooling.

**Design**

- The project IR is serialized to a `job.json` + dataset archive.
- **Colab:** generate a notebook with cells: install deps, download data (user-authorized), train, export, zip results. User runs it; downloads the result; imports back into Forge.
- **Kaggle:** same, with a dataset upload step.
- **Modal/HF Jobs:** a hosted function with a queue; user pays via their own account or platform credits. Requires a small API + auth; add in v2.
- **Local runner (optional):** a CLI (`forja run job.json`) that uses the user's GPU via PyTorch; communicates over localhost WebSocket. Great for power users and privacy.
- **Consent:** before any upload, show exactly what will be sent (data size, destination, retention), require an explicit click, and never upload by default.
- **Cost transparency:** show estimated GPU minutes and cost before launch.

### 8.11 Performance budgets

| Metric | Target |
|---|---|
| First contentful paint | < 1.5 s on a mid-tier laptop, 4G |
| Time to interactive (editor) | < 3 s |
| Initial JS (gzipped) | < 300 KB; trainers lazy-loaded |
| Editor frame rate during training | 60 fps (training in worker) |
| Tab memory (idle, medium project) | < 500 MB |
| Training memory warning | 80% of estimated device budget |
| Training hard stop | 3 GB (configurable) |
| Model download (default template) | < 25 MB (quantized) |
| Play inference latency | < 100 ms/frame for MobileNetV3-Small on WebGPU |
| Autosave latency | < 50 ms, debounced 1 s |
| Project open (1k items) | < 2 s |

### 8.12 Key technical risks and spikes

Run these in Phase 0 before committing to the architecture:

1. **TFJS transfer learning benchmark.** MobileNetV3-Small, 1,000 images, 224px, 15 epochs, on Chrome/Windows (RTX 3060), MacBook M1, and a mid-range Android. Measure time, memory, and thermal throttling.
2. **WebGPU autograd prototype.** Implement matmul, conv, ReLU, softmax, cross-entropy, and SGD for a small CNN; compare gradients to PyTorch; measure speed vs. TFJS WebGL.
3. **ONNX round-trip.** Export the v1 model set from the IR; validate with `onnx.checker`; run in `onnxruntime-web` and compare outputs.
4. **OPFS at scale.** 5,000 images + 20 checkpoints; measure write/read throughput, quota behavior, and eviction.
5. **COOP/COEP on GitHub Pages.** `coi-serviceworker` + ONNX Runtime Web multithread; verify Safari/Firefox behavior.
6. **Resume after crash.** Kill the tab mid-training; reload; resume from checkpoint; verify optimizer state and metrics continuity.
7. **Safari/iOS memory ceiling.** Find the practical limit for MobileNetV3 training and Play; document it.

**Kill/pivot criteria:** if TFJS training is >3× slower than a reasonable baseline on the target devices, or if Safari cannot train the default template without crashing, narrow v1 to tabular + tiny CNN and move image transfer learning to the Compute Bridge.

---

## 9. Feasibility and model support matrix

### 9.1 What the browser can actually do

**Confirmed capabilities**

- WebGPU compute shaders in Chrome/Edge (113+), Safari 26, Firefox 141+ (Windows) / 145+ (macOS Apple Silicon), Chrome Android 121+, Safari iOS 26.
- WebGL2 everywhere; TFJS training via WebGL is mature.
- WASM SIMD + threads (threads require COOP/COEP).
- OPFS for large local files; IndexedDB for structured data.
- WebCodecs for video frame extraction; Web Audio for audio processing.
- `getUserMedia` for webcam/mic; `MediaRecorder` for capture.
- ONNX Runtime Web and `transformers.js` for inference, including WebGPU.

**Hard limits**

- WebGPU default `maxBufferSize` is 256 MiB and `maxStorageBufferBindingSize` is 128 MiB; adapters may support more, but you must request limits explicitly and handle refusal.
- Browser tab memory is typically 2–4 GB on desktop, much less on mobile; Safari/iOS is the tightest.
- No multi-GPU, no NVLink, no unified memory pool across tabs.
- WebGPU is still evolving; driver bugs and device loss are real.
- TFJS WebGPU training is not production-ready; use WebGL for training in v1.
- ONNX Runtime Web is inference-focused; it is not a training runtime.

### 9.2 Realistic training times (order of magnitude)

These are planning estimates, not guarantees; calibrate in Phase 0.

| Task | Data | Model | Device | Time |
|---|---|---|---|---|
| Tabular classification | 10k rows, 20 features | MLP 2×64 | Laptop CPU/WASM | < 1 min |
| Tiny CNN | 2k images, 64×64 | 3 conv blocks | WebGL, integrated GPU | 2–5 min |
| Image transfer | 1k images, 224px | MobileNetV3-Small | WebGL, RTX 3060 | 3–8 min |
| Image transfer | 5k images, 224px | MobileNetV3-Small | WebGL, M1 Pro | 10–20 min |
| Image transfer | 1k images, 224px | EfficientNet-Lite0 | WebGL, M1 Pro | 8–15 min |
| Audio classification | 2k clips, 2 s | Small CNN | WebGL, laptop | 5–15 min |
| Text classification | 5k sentences | MiniLM embeddings + head | WebGPU/WASM | 2–10 min |
| DistilBERT full fine-tune | 5k sentences | 66M | Browser | Not recommended; use Compute Bridge |
| Small LM LoRA | 10M tokens | 135M | WebGPU, 16 GB unified | Hours–days; research-grade |

### 9.3 Device capability detection

At startup, run a lightweight probe and show a **capability card**:

- WebGPU available? Adapter name? `maxBufferSize`? `maxStorageBufferBindingSize`? `shader-f16`?
- WebGL2? Max texture size? Renderer string?
- WASM SIMD? Threads? `SharedArrayBuffer`?
- `navigator.storage.estimate()` quota and usage.
- `navigator.deviceMemory` (where available), hardware concurrency.
- Battery/charging state (if permitted).
- Recommended backend and max model size.

Do not fingerprint beyond what is needed; keep it local and explain why it is being read.

### 9.4 Browser support matrix (v1)

| Browser | Train | Play | Notes |
|---|---|---|---|
| Chrome / Edge (desktop) | ✅ WebGL/WebGPU | ✅ | Primary target |
| Firefox (desktop) | ✅ WebGL; WebGPU where available | ✅ | Test WebGPU flags/driver differences |
| Safari (macOS) | ✅ WebGL; WebGPU on Safari 26+ | ✅ | Watch memory; test COOP/COEP |
| Chrome Android | ⚠️ Tiny models only | ✅ | Memory limits; UI is view/play |
| Safari iOS | ⚠️ Tiny models only | ✅ | Tightest memory; no background training |
| Chromebooks | ✅ Tabular/tiny CNN | ✅ | Important for classrooms |

---

## 10. Data model and file formats

### 10.1 Supported import formats

| Data | Formats |
|---|---|
| Images | JPEG, PNG, WebP, GIF (first frame), BMP |
| Audio | WAV, MP3, OGG, FLAC |
| Video | MP4, WebM (frame extraction only) |
| Tabular | CSV, TSV, JSONL, Parquet (v1.1) |
| Text | TXT, CSV, JSONL |
| Annotations | Forge JSON; COCO JSON (v1.1); YOLO TXT (v1.1); Pascal VOC XML (v1.1) |
| Projects | `.forja` (zip bundle) |

### 10.2 Export formats

| Artifact | Formats |
|---|---|
| Model | TFJS, ONNX, PyTorch + safetensors, TFLite (remote), CoreML (remote), GGUF (remote) |
| Dataset | Original files; COCO/YOLO export (v1.1); manifest JSONL |
| Run | `metrics.jsonl`, `config.json`, `model-card.md`, `report.html` |
| Project | `.forja` bundle; recipe JSON |
| Demo | Static HTML + model; Gradio app (v1.1); embed snippet |

### 10.3 Versioning and migrations

- `schemaVersion` semver.
- Migrations are pure functions `(old) => new`, tested with fixtures.
- Never mutate user data destructively; keep a backup of the old `project.json` in the bundle.
- Content hashes for datasets and models; runs reference hashes.
- "Project format changelog" in docs.

### 10.4 Deduplication and integrity

- SHA-256 for exact duplicates; perceptual hash (pHash/dHash) for near-duplicates.
- Store one blob per hash; reference counts in metadata.
- Verify hashes on import; warn on mismatch.
- Zip bundle integrity: CRC + manifest.

---

## 11. Extensibility and APIs

### 11.1 Plugin model (v2)

A plugin is a signed ES module with a manifest:

```ts
export interface ForgePlugin {
  id: string;
  version: string;
  name: string;
  description: string;
  permissions: Array<'read:dataset' | 'write:dataset' | 'register:node' | 'register:importer' | 'register:exporter'>;
  nodes?: NodeDefinition[];
  importers?: ImporterDefinition[];
  exporters?: ExporterDefinition[];
  activate(ctx: PluginContext): Promise<void>;
}
```

- **Capability-based permissions**, granted at install time and shown in plain language.
- **Sandboxed worker** for plugin code; no DOM access; explicit message API.
- **No network by default**; `fetch` requires a declared host allowlist.
- **Version pinning** and a compatibility range (`forge: ">=1.0 <2.0"`).
- **Marketplace review** for security and licensing.
- **Kill switch** to disable a plugin version remotely (a signed blocklist fetched at startup).

### 11.2 Custom code nodes

- A code node runs in a sandboxed worker with a typed input/output contract.
- Allowed: pure computation on tensors/arrays; no DOM, no network, no dynamic import.
- Limits: CPU time, memory, output size.
- "Advanced" only; hidden by default.
- Export: code nodes are included in the `.forja` bundle and clearly marked "requires code."

### 11.3 Embed API

```html
<forja-playground
  src="/models/leaf-classifier/model.json"
  task="image-classification"
  labels='["healthy","rust"]'
  input="webcam"
  theme="auto"
></forja-playground>
```

- Web component, shadow DOM, no framework dependency.
- Loads a model + preprocessing manifest; runs inference on WebGPU/WASM.
- Events: `prediction`, `ready`, `error`.
- Size target: < 150 KB gzipped (excluding model).

### 11.4 CLI (v2)

```
forja init my-project
forja train --project ./project.json --data ./images --epochs 15
forja export --format onnx
forja validate --project ./project.json
```

- Node-based CLI using the same core packages.
- Useful for CI, reproducibility, and power users.
- `forja validate` checks schema, dataset hashes, and export compatibility.

### 11.5 Integrations

| Integration | v1 | v2 | Notes |
|---|---|---|---|
| Hugging Face Hub | Download models | Push models/datasets, OAuth device flow | Model cards, licenses |
| GitHub | Deploy app | Project sync, Releases, PR experiments | Fine-grained PAT; no server for v1 |
| Colab/Kaggle | Generate notebook | One-click run + import result | Free compute |
| Modal/HF Jobs | — | Hosted jobs, pay-as-you-go | Needs small API |
| Label Studio/CVAT | Import/export formats | Direct API sync | Don't rebuild annotation |
| W&B/Comet | Export run JSON | Optional streaming | Don't rebuild tracking |
| Gradio/HF Spaces | — | Generate demo app | Easy publish |
| ComfyUI | — | Export workflow note | Different domain |

---

## 12. Security, privacy, and compliance

### 12.1 Privacy posture

- **Local-first:** datasets, models, and metrics stay in the browser by default.
- **Local training:** users can train models without an account or a dataset upload.
- **Explicit consent for cloud:** the Compute Bridge shows exactly what will be sent and where; default is off.
- **Page measurement:** the GitHub Pages site uses Google Analytics with analytics cookies enabled by default and opt-in cookie settings for the EEA, UK and Switzerland. Advertising features are disabled. The hosted studio is intended for adults (18+). Microsoft Clarity measures clicks and scrolling with masked session replays and cookie storage disabled. Privacy & analytics in Settings saves an opt-out for both services across these sites in this browser. Ask before collecting additional usage events. Exclude dataset content, labels, file names, prompts, and model weights.
- **Crash reports:** opt-in; scrub URLs and file paths; no screenshots by default.
- **Data export/delete:** "Export all data" and "Delete all local data" in settings; deleting is immediate and verified.

### 12.2 Threat model

| Threat | Vector | Mitigation |
|---|---|---|
| Malicious model file | Crafted ONNX/TFJS weights exploit parser or cause OOM | Parse in a worker with size/time limits; validate graph; cap tensor sizes; no dynamic import; treat all model files as untrusted |
| Malicious dataset | Crafted image/audio exploits decoder | Use browser decoders; catch errors; isolate in worker; limit dimensions/duration |
| Malicious plugin | Code execution, data exfiltration | Sandboxed worker; capability permissions; no network by default; review; kill switch |
| XSS | User-provided project names, labels, metadata | Escape all output; React auto-escaping; CSP; no `dangerouslySetInnerHTML` |
| Supply chain | Compromised npm package | Lockfile, `pnpm audit`, Dependabot, pinned versions, provenance, SRI for any CDN |
| Token theft | GitHub/HF tokens in localStorage | Keep tokens in memory only; use device flow; never log; clear on close |
| Clickjacking | Embedding the app | `frame-ancestors 'none'` via meta/CSP where possible; Cloudflare headers if needed |
| Denial of service | Huge uploads, zip bombs | Size limits, decompression ratio limits, streaming, cancel |
| Prompt injection in data | Text/HTML in labels or datasets | Treat as data; never execute; sanitize when rendering; no auto-fetch of URLs from content |

### 12.3 Security headers

GitHub Pages cannot set headers. Use:

- `<meta http-equiv="Content-Security-Policy" ...>` for a partial CSP (works for some directives, not all).
- `coi-serviceworker` for COOP/COEP.
- Cloudflare proxy (or Cloudflare Pages) if full headers are required:

```
Content-Security-Policy:
  default-src 'self';
  script-src 'self' 'wasm-unsafe-eval';
  worker-src 'self' blob:;
  img-src 'self' blob: data:;
  media-src 'self' blob:;
  connect-src 'self' https://huggingface.co https://cdn.jsdelivr.net;
  frame-ancestors 'none';
  base-uri 'self';
  form-action 'self';
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
Cross-Origin-Resource-Policy: same-origin
Referrer-Policy: no-referrer
Permissions-Policy: camera=(self), microphone=(self), geolocation=()
X-Content-Type-Options: nosniff
```

- Note: `wasm-unsafe-eval` is needed for WASM; avoid `unsafe-eval`.
- Test with `web.dev/coop-coep` and browser devtools.

### 12.4 Licensing and provenance

- **Code:** Apache-2.0 (patent grant, commercial-friendly).
- **Templates/docs:** CC-BY-4.0.
- **Model zoo:** only permissive licenses (Apache-2.0, MIT, BSD). Avoid AGPL YOLO in the core; offer it as an optional plugin with a clear license warning.
- **Datasets:** never bundle data with unclear licensing; sample datasets must be CC0/CC-BY with attribution.
- **User content:** user retains ownership; Forge claims no rights; export includes a license field.
- **Model card:** generated with base model, dataset, metrics, limitations, license, and intended use.
- **Provenance:** sign release artifacts (Sigstore/cosign or GitHub attestations); publish checksums; SLSA build provenance for CI.

### 12.5 Acceptable use and legal

- Terms of Service and Acceptable Use Policy (no illegal content, no non-consensual imagery, no medical/legal advice claims).
- Because v1 is local and serverless, the operator does not receive user content; still publish a clear privacy policy.
- GDPR/CCPA: document the lawful basis and deletion process for analytics. Google receives the page path, device information and IP address.
- Export control / sanctions: not applicable to a local tool, but model licenses may have restrictions; surface them.
- GitHub Pages ToS: not for commercial SaaS; see §8.9.

---

## 13. Quality engineering

### 13.1 Test pyramid

| Layer | What | Tools |
|---|---|---|
| Unit | Tensor ops, shape inference, serializers, parsers, migrations | Vitest |
| Golden | Model outputs vs. PyTorch/ONNX reference within tolerance | Vitest + fixtures |
| Property | Shape inference invariants, graph validation, zip/import fuzzing | fast-check |
| Integration | Data pipeline, training loop (tiny model), export round-trip | Vitest + Playwright |
| E2E | Full journeys: template → data → train → play → export | Playwright |
| Visual | Editor layout, charts, dark/light, responsive | Playwright screenshots |
| Accessibility | Axe scans, keyboard-only flows | Playwright + axe |
| Performance | Training throughput, memory, load time | Nightly benchmarks |
| Device | Chrome/Firefox/Safari, Windows/macOS/Linux/Android/iOS | BrowserStack/Sauce Labs |

### 13.2 Golden tensor tests

- Generate reference inputs/outputs in PyTorch for every supported op and layer.
- Serialize as compact fixtures (JSON/binary).
- Compare with tolerance (e.g., `atol=1e-4`, `rtol=1e-3`).
- Run on every backend (WebGL, WASM, WebGPU when available).
- Any new kernel requires a test before merge ("no kernel without a test").

### 13.3 E2E scenarios

1. Create project from template → train 1 epoch → Play → export ONNX.
2. Import 50 images → label → health check finds duplicate → remove → train.
3. Resume training after reload.
4. Export `.forja` → clear storage → import → verify hashes.
5. Webcam permission denied → graceful fallback to upload.
6. WebGPU unavailable → falls back to WebGL/WASM with a visible notice.
7. Out-of-memory → shows recovery options, no data loss.
8. Keyboard-only: create project, train, export.
9. Screen reader: training status announced.
10. Offline: reload with no network → app shell + cached model works.

### 13.4 Fuzzing and robustness

- Fuzz importers (zip, CSV, JSON, image headers) with malformed inputs.
- Fuzz graph validation (cycles, type mismatches, missing ports).
- Fuzz ONNX parser with random protobufs (bounded).
- Test quota exhaustion, device loss, tab kill, network failure, corrupted OPFS.

### 13.5 Performance testing

- Nightly benchmark on a fixed device (or a documented reference laptop).
- Track: time/epoch, samples/s, peak memory, first-load time, inference latency.
- Regression threshold: >15% slowdown fails the nightly; investigate.
- Publish a public benchmark page (device matrix) for transparency.

### 13.6 Release process

- Trunk-based development; short-lived branches.
- Conventional commits; changesets for versioning.
- Preview deploys per PR (Cloudflare Pages/Vercel or GitHub Pages preview via Actions).
- Release: tag → build → sign → deploy → smoke test → announce.
- Rollback: keep the previous build artifact; GitHub Pages deploy is atomic; service worker versioned.
- Support policy: last two minor versions; schema migrations for older projects.

### 13.7 Telemetry and error reporting

- **App events and error reports** require opt-in. See section 12.1 for hosted page measurement.
- Events: app opened, template chosen, training started/completed/failed, export format, backend, device class (not exact model), error code.
- Never: dataset content, labels, file names, prompts, model weights, IP addresses (or truncate/anonymize).
- Document the analytics provider, the data it receives, and how long it retains that data.
- Error boundaries with "copy diagnostics" (browser, backend, stack, recent logs) — user decides whether to share.

---

## 14. Delivery plan

### 14.1 Team

| Role | FTE | Responsibilities |
|---|---|---|
| Product designer | 1 | UX, visual design, prototypes, usability tests |
| Frontend engineer | 1–2 | Editor, graph, data studio, state, accessibility |
| ML systems engineer | 1 | Training runtime, backends, export, performance |
| Platform/DevOps | 0.5 | CI/CD, GitHub Pages, monitoring, release |
| QA/community | 0.5 | Test matrix, docs, templates, support |

Minimum viable team: 3 FTE (designer + 2 engineers) with part-time QA. Realistic public beta: 5–6 months.

### 14.2 Phase 0 — Discovery and spikes (2–3 weeks)

**Deliverables**

- This plan, refined with spike results.
- Clickable Figma prototype of the editor shell and first-run flow.
- Technical spike report: TFJS benchmark, WebGPU autograd prototype, ONNX round-trip, OPFS scale, COOP/COEP, Safari limits.
- Decision on v1 task scope and runtime.

**Exit criteria**

- Default template trains in <10 minutes on a mid-tier laptop and <5 minutes on an M1/RTX-class machine.
- ONNX export round-trips within tolerance.
- GitHub Pages deployment with COOP/COEP works in Chrome, Firefox, Safari.
- No blocker for the first-run flow.

### 14.3 Phase 1 — MVP (8–10 weeks)

| Milestone | Weeks | Deliverables | Exit criteria |
|---|---|---|---|
| M1 Shell | 1–2 | App shell, routing, theme, project store, autosave, undo/redo | Create/open/save project; survive reload |
| M2 Data Studio | 3–4 | Image import, labeling, splits, health checks, augmentation preview | 500 images imported and labeled without crashes |
| M3 Model + Train | 5–7 | Templates, layer stack, inspector, TFJS training, metrics, checkpoints, resume | Default template trains end-to-end; pause/resume works |
| M4 Evaluate + Play | 8 | Metrics, confusion matrix, error gallery, webcam/file Play | User can identify failures and test live |
| M5 Ship | 9 | TFJS/ONNX/PyTorch export, model card, share/import | Exported ONNX runs in onnxruntime-web; PyTorch script runs |
| M6 Polish | 10 | Onboarding, templates, a11y, performance, docs, deploy | Public beta checklist passes |

**Public beta checklist**

- 5 templates with sample data.
- First model in <10 minutes on the reference laptop.
- No P0/P1 bugs in the core flow.
- Works in Chrome, Edge, Firefox, Safari (desktop).
- Offline after first load.
- Privacy policy, ToS, docs, and a feedback link.
- Deployed to GitHub Pages with a custom domain.

### 14.4 Phase 2 — v1.1 (6–8 weeks)

- Audio classification + keyword spotting.
- Object detection (annotation + fine-tune + mAP).
- Tabular regression + preprocessing UI.
- Text classification (embeddings + head).
- Grad-CAM, run comparison, AutoML (random search).
- Compute Bridge: Colab notebook generation.
- Dataset import/export: COCO, YOLO, VOC.
- TFLite/CoreML export via Compute Bridge.

### 14.5 Phase 3 — v1.2/v2 (10–14 weeks)

- Native WebGPU training engine (if the spike justifies it).
- Segmentation + pose.
- GitHub project sync and PR-based experiments.
- Plugin API + marketplace (curated).
- HF Hub push/pull, Gradio demo export.
- Real-time collaboration (research spike).

### 14.6 Phase 4 — v3 (12+ weeks)

- Small LM LoRA fine-tuning (WebGPU + Compute Bridge).
- RL module (grid worlds, simple environments).
- Team workspaces, SSO, quotas (commercial).
- Mobile authoring.
- Public marketplace with revenue share.

### 14.7 Effort estimate

| Phase | Person-weeks | Calendar (3–4 FTE) |
|---|---|---|
| Phase 0 | 6–9 | 2–3 weeks |
| Phase 1 (MVP) | 30–40 | 8–10 weeks |
| Phase 2 (v1.1) | 24–32 | 6–8 weeks |
| Phase 3 (v1.2/v2) | 40–56 | 10–14 weeks |
| Phase 4 (v3) | 48+ | 12+ weeks |

**Total to a credible v1.0:** ~70–90 person-weeks, 5–7 months with 3–4 FTE. Add 20–30% contingency for WebGPU/browser surprises.

### 14.8 Critical path

1. Training runtime choice and benchmark (Phase 0) — everything depends on it.
2. Data pipeline + OPFS storage (M2) — without data, no training.
3. Training loop + checkpoints (M3) — the core value.
4. ONNX export (M5) — the credibility test.
5. First-run UX (M6) — the growth engine.

### 14.9 Launch plan

- **Pre-launch:** 20–30 usability tests; 5 design partners (teacher, indie dev, domain expert); private beta; fix onboarding.
- **Launch channels:** Hacker News "Show HN", Product Hunt, r/MachineLearning, r/webdev, r/Teachers, GitHub Trending, Hugging Face community, YouTube demo, TikTok/Shorts 30-second demo.
- **Content:** "Train an image classifier in your browser in 5 minutes" (blog + video), "Why we built a game engine for AI", "What runs in the browser (and what doesn't)".
- **Community:** Discord/Matrix, GitHub Discussions, template contributions, monthly "show your model" thread.
- **Metrics:** activation rate, time-to-first-model, export rate, 7-day retention, NPS.

### 14.10 Cost model

| Item | v1 cost | Notes |
|---|---|---|
| Hosting | $0 | GitHub Pages |
| Domain | ~$12/year | Optional |
| CDN for weights | $0–$20/month | HF Hub/jsDelivr free tier; Cloudflare R2 if needed |
| CI | $0–$50/month | GitHub Actions free minutes; no GPU |
| Design/assets | $0–$2,000 one-time | Icons, illustrations, sample data |
| Compute Bridge | user-paid | Colab/Kaggle free; Modal/RunPod pass-through |
| Total | ~$0–$100/month + user compute | Very low burn |

If commercial: add Cloudflare Pages/Workers, auth (Supabase/Clerk), payments (Stripe), support, and legal review; expect $100–$500/month before revenue.

### 14.11 First 10 working days

A concrete kickoff, assuming the plan is approved:

| Day | Work | Output |
|---|---|---|
| 1 | Repo, CI, Vite + React + TypeScript shell, GitHub Pages deploy | A live "hello editor" URL |
| 2 | Design tokens, app shell (top bar, panels, modes), command palette skeleton | Clickable shell |
| 3 | Project schema, Zustand store, autosave to IndexedDB, undo/redo | Create/open/save a project |
| 4 | OPFS blob store, image import + thumbnails, dataset grid | Import 100 images and see them |
| 5 | Labeling UI, splits, class balance chart | Label a toy dataset |
| 6 | TFJS MobileNetV3 transfer-learning spike; measure time/memory on 2 devices | Spike report #1 |
| 7 | Training worker + metrics streaming + live chart | Train the toy dataset end-to-end |
| 8 | Play view: webcam + file upload + top-k predictions | A working demo |
| 9 | ONNX export spike from the model IR; validate with `onnxruntime-web` | Spike report #2 |
| 10 | Review, re-scope, update this plan; decide Phase 1 go/no-go | Go/no-go memo |

The goal of the first 10 days is not a polished product. It is to **retire the two biggest risks** — training speed and export correctness — before investing in the editor.

---

## 15. Metrics and success criteria

### 15.1 North star

**Weekly successful model exports** — a user trained a model on their own data and exported a portable artifact. This captures value delivered, not vanity visits.

### 15.2 Funnel

| Stage | Metric | Target (6 months post-launch) |
|---|---|---|
| Visit | Unique visitors | 50k |
| Start | Project created | 20% of visitors |
| Data | ≥20 examples imported | 60% of projects |
| Train | Training completed | 50% of projects |
| Evaluate | Evaluation viewed | 70% of completed runs |
| Play | Play used | 60% of completed runs |
| Ship | Model exported | 35% of completed runs |
| Return | 7-day retention | 25% |

### 15.3 Quality metrics

- Crash-free sessions: ≥99.5%.
- Training failure rate: <2% (excluding user error/OOM).
- OOM recovery success: >80% (user continues with a smaller config).
- Export success rate: >98%.
- Time-to-first-model (median): <10 minutes.
- p95 editor frame time during training: <16 ms.
- Accessibility: 0 critical axe violations in core flows.

### 15.4 Community metrics

- GitHub stars, forks, contributors.
- Templates contributed and used.
- Discord/Matrix active members.
- Issues: median first response <48h; P0 fix <7 days.
- Model gallery submissions.

### 15.5 Instrumentation plan

- Local event queue; opt-in upload; batch every 30s.
- Events are schema-versioned and documented.
- Dashboards: funnel, backend distribution, device classes, error codes, performance percentiles.
- Privacy review before adding any event.

---

## 16. Risks and mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| 1 | Browser memory/performance makes training too slow | High | High | Scope to small models; calibration + ETA; fallback ladder; Compute Bridge; kill criteria |
| 2 | WebGPU fragmentation/driver bugs | High | Medium | WebGL/WASM fallbacks; device matrix testing; device-loss recovery; feature flags |
| 3 | TFJS WebGPU training gap / TFJS stagnation | Medium | High | Use WebGL for v1 training; abstract backend; prototype native engine; don't over-promise |
| 4 | GitHub Pages limits (1 GB, 100 GB, no headers) | Medium | Medium | CDN for weights; tiny app; coi-serviceworker; Cloudflare if commercial |
| 5 | Users expect GPT-scale training | High | Medium | Clear positioning; model size calculator; "what runs here" page; compute bridge |
| 6 | Dataset size overwhelms local storage | Medium | High | OPFS quotas; streaming; thumbnails; "dataset too large" guidance; remote datasets |
| 7 | Safari/iOS crashes on default template | Medium | High | Cap model size; test early; mobile read-only v1; recommend desktop |
| 8 | ONNX export mismatch/bugs | Medium | High | IR-first design; golden tests; `onnx.checker`; runtime comparison; CI |
| 9 | Model/dataset licensing traps (e.g., YOLO AGPL) | Medium | Medium | Curated permissive zoo; license metadata; warnings; plugin for restricted models |
| 10 | Security issue in model parsing | Low | High | Worker sandbox; size/time limits; validation; no dynamic import; fuzzing |
| 11 | Scope creep ("build Unity") | High | High | Strict v1 wedge; MoSCoW; milestone exit criteria; say no |
| 12 | Poor retention after the first demo | Medium | High | Real export path; templates for real use cases; community; education; GitHub sync |
| 13 | Monetization conflicts with open source | Medium | Medium | Open-core; hosted convenience; marketplace; transparent governance |
| 14 | Key-person dependency | Medium | High | Document architecture; pair on critical paths; open source; contributor guides |
| 15 | Browser API changes (WebGPU/WebNN) | Medium | Medium | Feature detection; pin versions; polyfills/fallbacks; track specs |
| 16 | Legal/privacy claim violated by a third-party integration | Low | High | Consent screens; data-flow diagrams; no silent uploads; audit |

### 16.1 Kill criteria / pivot options

- If browser training cannot hit <10 minutes for the default image template on a mid-tier laptop, pivot v1 to **tabular + audio + tiny CNN**, and make image transfer learning a Compute Bridge feature.
- If users consistently export but never return, pivot to a **template/recipe library** and a **one-click deploy** product.
- If retention is driven by education, pivot to a **classroom product** with assignments, teacher dashboards, and district licensing.
- If the native WebGPU engine is too costly, stay on TFJS WebGL and invest in **data tooling + UX**, which is the real differentiator.

---

## 17. Open decisions

| # | Decision | Options | Recommendation | Owner | Deadline |
|---|---|---|---|---|---|
| 1 | Product name | Forge / Foundry / Loom / other | Forge (validate trademark) | Founder | Phase 0 |
| 2 | License | Apache-2.0 / MIT / AGPL / dual | Apache-2.0 | Founder | Phase 0 |
| 3 | v1 tasks | Image only / image+tabular / image+audio | Image + tabular | Product | Phase 0 |
| 4 | Training runtime | TFJS / native WebGPU / Burn | TFJS WebGL for v1; prototype WebGPU | ML eng | Phase 0 |
| 5 | Hosting | GitHub Pages / Cloudflare Pages | GitHub Pages for OSS; Cloudflare if commercial | Platform | Phase 0 |
| 6 | Accounts | None / optional / required | None in v1 | Product | Phase 0 |
| 7 | Compute Bridge | Colab / Modal / both | Colab first | ML eng | Phase 1 |
| 8 | Mobile | None / play-only / full | Play-only in v1 | Design | Phase 1 |
| 9 | Plugin API | Now / v2 / never | v2 | Eng | Phase 2 |
| 10 | Telemetry | None / opt-in / opt-out | Opt-out for hosted page measurement, opt-in for app events | Product | Phase 1 |
| 11 | Graph vs. wizard default | Graph first / wizard first | Wizard first, graph as advanced | Design | Phase 0 |
| 12 | Marketplace | Curated / open / none | Curated in v2 | Product | Phase 3 |

### 17.1 Decision log template

```
Date:
Decision:
Context:
Options considered:
Chosen:
Consequences:
Owner:
Revisit date:
```

---

## 18. Appendices

### Appendix A — Glossary

| Term | Definition |
|---|---|
| **Backbone** | A pretrained feature extractor (e.g., MobileNetV3) reused for a new task |
| **Batch** | A group of examples processed together in one training step |
| **Checkpoint** | A saved snapshot of model weights (and optimizer state) |
| **Epoch** | One full pass over the training set |
| **Fine-tuning** | Continuing training of a pretrained model on new data |
| **IR** | Intermediate representation: Forge's runtime-independent model description |
| **LoRA** | Low-Rank Adaptation: train small adapter matrices instead of all weights |
| **ONNX** | Open Neural Network Exchange, a portable model format |
| **OPFS** | Origin Private File System, a browser-local filesystem |
| **Overfitting** | Memorizing training data; validation performance degrades |
| **Transfer learning** | Reusing a pretrained model's features for a new task |
| **WebGPU** | Modern browser API for GPU compute and rendering |
| **WASM** | WebAssembly, a portable binary format for near-native speed |

### Appendix B — References

**Browser ML runtimes**

- Transformers.js documentation — https://huggingface.co/docs/transformers.js
- ONNX Runtime Web — https://onnxruntime.ai/docs/tutorials/web/
- TensorFlow.js — https://github.com/tensorflow/tfjs
- TFJS WebGPU backend (training caveat) — https://github.com/tensorflow/tfjs/blob/master/tfjs-backend-webgpu/README.md
- Burn (Rust, WebGPU/WASM, autodiff) — https://github.com/tracel-ai/burn
- webgpu-torch — https://github.com/praeclarum/webgpu-torch
- Piston / Sequence Toy — https://vin.how/blog/train-a-language-model-in-your-browser

**Web platform**

- WebGPU support in major browsers — https://web.dev/blog/webgpu-supported-major-browsers
- WebGPU implementation status — https://github.com/gpuweb/gpuweb/wiki/Implementation-Status
- GPUSupportedLimits (default limits) — https://developer.mozilla.org/en-US/docs/Web/API/GPUSupportedLimits
- OPFS — https://developer.mozilla.org/en-US/docs/Web/API/File_System_API/Origin_private_file_system
- Storage quotas — https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria
- coi-serviceworker — https://github.com/gzuidhof/coi-serviceworker

**Hosting and limits**

- GitHub Pages limits — https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits
- GitHub large files — https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github

**Prior art and market**

- Teachable Machine — https://teachablemachine.withgoogle.com/
- Teachable Machine FAQ (export formats) — https://teachablemachine.withgoogle.com/faq
- Roboflow — https://roboflow.com/
- Ultralytics Platform — https://platform.ultralytics.com/
- Hugging Face AutoTrain — https://huggingface.co/autotrain
- ComfyUI — https://github.com/comfyanonymous/ComfyUI
- TensorFlow Playground — https://playground.tensorflow.org/
- Label Studio — https://labelstud.io/
- CVAT — https://www.cvat.ai/

**Compute**

- Google Colab — https://colab.research.google.com/
- Kaggle Notebooks — https://www.kaggle.com/docs/notebooks
- Modal — https://modal.com/
- Hugging Face Jobs — https://huggingface.co/docs/hub/jobs

**Research / education**

- ConvNetJS — https://cs.stanford.edu/people/karpathy/convnetjs/
- micrograd — https://github.com/karpathy/micrograd
- "Moving Deep Learning into Web Browser: How Far Can We Go?" — https://arxiv.org/html/1901.09388v2

### Appendix C — Example `.forja` bundle layout

```
leaf-classifier.forja
├── project.json
├── README.md
├── model-card.md
├── assets/
│   ├── ds_01.jsonl          # item id, blob hash, label, split, metadata
│   ├── 3f2a...c1.jpg
│   └── ...
├── runs/
│   └── run_004/
│       ├── config.json
│       ├── metrics.jsonl
│       ├── checkpoints/
│       │   └── epoch-15/
│       └── artifacts/
│           ├── model.json
│           ├── weights.bin
│           └── model.onnx
└── exports/
    └── model-card.md
```

### Appendix D — Backend interface sketch (TypeScript)

```ts
export interface ModelSpec {
  id: string;
  input: { shape: number[]; dtype: 'float32' | 'uint8' };
  layers: LayerSpec[];
  output: { shape: number[]; activation: 'softmax' | 'sigmoid' | 'linear' };
}

export type LayerSpec =
  | { type: 'conv2d'; filters: number; kernel: number; stride: number; padding: 'same' | 'valid'; activation?: Activation }
  | { type: 'depthwiseConv2d'; kernel: number; stride: number; padding: 'same' | 'valid' }
  | { type: 'batchNorm' }
  | { type: 'maxPool'; pool: number; stride: number }
  | { type: 'globalAvgPool' }
  | { type: 'dense'; units: number; activation?: Activation }
  | { type: 'dropout'; rate: number }
  | { type: 'flatten' }
  | { type: 'reshape'; shape: number[] };

export type Activation = 'relu' | 'gelu' | 'silu' | 'sigmoid' | 'tanh' | 'softmax' | 'linear';

export interface TrainConfig {
  epochs: number;
  batchSize: number;
  optimizer: { type: 'sgd' | 'adam' | 'adamw'; lr: number; weightDecay?: number };
  loss: 'categoricalCrossentropy' | 'binaryCrossentropy' | 'mse' | 'mae';
  metrics: string[];
  seed: number;
  earlyStopping?: { patience: number; minDelta: number };
  augmentation?: AugmentationConfig;
}

export interface TrainCallbacks {
  onEpochEnd(epoch: number, metrics: Record<string, number>): void;
  onBatchEnd(batch: number, metrics: Record<string, number>): void;
  onCheckpoint(path: string, metrics: Record<string, number>): Promise<void>;
  shouldStop(): boolean;
}

export interface TrainResult {
  runId: string;
  bestEpoch: number;
  metrics: Record<string, number>;
  artifacts: { format: ExportFormat; path: string }[];
}
```

### Appendix E — Export compatibility matrix

| Source layer | TFJS | ONNX | PyTorch | TFLite | CoreML |
|---|---|---|---|---|---|
| Dense | ✅ | ✅ | ✅ | ✅ | ✅ |
| Conv2D | ✅ | ✅ | ✅ | ✅ | ✅ |
| DepthwiseConv2D | ✅ | ✅ | ✅ | ✅ | ✅ |
| BatchNorm | ✅ | ✅ | ✅ | ✅ | ✅ |
| ReLU/GELU/SiLU | ✅ | ✅ | ✅ | ✅ | ✅ |
| MaxPool/AvgPool | ✅ | ✅ | ✅ | ✅ | ✅ |
| GlobalAvgPool | ✅ | ✅ | ✅ | ✅ | ✅ |
| Dropout | ✅ (identity at inference) | ✅ (identity) | ✅ | ✅ | ✅ |
| Softmax | ✅ | ✅ | ✅ | ✅ | ✅ |
| Reshape/Flatten | ✅ | ✅ | ✅ | ✅ | ✅ |
| Concatenate/Add | ✅ | ✅ | ✅ | ✅ | ✅ |
| Attention (v2) | ✅ | ⚠️ | ✅ | ⚠️ | ⚠️ |
| LSTM/GRU (v2) | ✅ | ✅ | ✅ | ✅ | ✅ |

### Appendix F — Deployment checklist (GitHub Pages)

- [ ] `vite.config.ts` has the correct `base` for the repo path.
- [ ] `index.html` includes the CSP meta tag and `coi-serviceworker.js`.
- [ ] `public/coi-serviceworker.js` is present and served from the same origin.
- [ ] Service worker caches the app shell and versioned model files.
- [ ] Model weights are hosted on a CDN (HF Hub/jsDelivr/Releases), not in the repo.
- [ ] GitHub Actions workflow builds, tests, and deploys on `main`.
- [ ] `404.html` fallback for SPA routing.
- [ ] `CNAME` for a custom domain (optional).
- [ ] HTTPS enforced; no mixed content.
- [ ] Lighthouse: performance ≥90, accessibility ≥95, PWA installable.
- [ ] Test in Chrome, Firefox, Safari, Edge; mobile viewport.
- [ ] Verify COOP/COEP with `crossOriginIsolated === true`.
- [ ] Privacy policy, ToS, and feedback link present.
- [ ] Rollback artifact retained.

### Appendix G — 10-minute onboarding script

1. **0:00** — Hero: "Train an AI model in your browser. No uploads. No accounts." Button: "Try it with sample images."
2. **0:30** — Template loads: 60 leaf images already labeled "Healthy" / "Rust." A toast: "This is a real dataset. Train it, then swap in your own."
3. **1:00** — Click **Train**. The inspector shows "MobileNetV3-Small · ~45 s/epoch · ~420 MB." A progress bar and live sample grid appear.
4. **2:30** — Training completes. "94% validation accuracy." Button: **Play**.
5. **3:00** — Play opens with the webcam. The model labels a leaf in the room. Confidence bars animate. "Add this to the dataset" button.
6. **4:00** — "Now make it yours." Drag in 20 photos. Labels auto-suggest; the health check flags a duplicate.
7. **6:00** — Retrain. The overfit detector suggests stronger augmentation. Click "Apply."
8. **8:00** — Evaluate: confusion matrix, error gallery. One mislabeled image is fixed inline.
9. **9:00** — Ship: download ONNX, copy the embed snippet, or publish a demo.
10. **10:00** — "Your model is yours. No lock-in." Share link.

### Appendix H — Competitive feature matrix

| Feature | Forge | Teachable Machine | Roboflow | ComfyUI | SageMaker Canvas |
|---|---|---|---|---|---|
| Local-first training | ✅ | ✅ | ❌ | ✅ | ❌ |
| No account | ✅ | ✅ | ❌ | ✅ | ❌ |
| Image classification | ✅ | ✅ | ✅ | ⚠️ | ✅ |
| Object detection | v1.1 | ❌ | ✅ | ⚠️ | ✅ |
| Segmentation | v2 | ❌ | ✅ | ⚠️ | ✅ |
| Audio | v1.1 | ✅ | ❌ | ⚠️ | ⚠️ |
| Tabular | ✅ | ❌ | ❌ | ❌ | ✅ |
| Text/LLM | v2/v3 | ❌ | ⚠️ | ⚠️ | ⚠️ |
| Evaluation depth | ✅ | ❌ | ✅ | ❌ | ✅ |
| Visual graph | ✅ | ❌ | ⚠️ | ✅ | ✅ |
| Export ONNX | ✅ | ❌ | ✅ | ⚠️ | ✅ |
| Open source | ✅ | ❌ | ❌ | ✅ | ❌ |
| Offline | ✅ | ⚠️ | ❌ | ✅ | ❌ |
| Price | Free | Free | Freemium | Free | Paid |

### Appendix I — Rough cost model (commercial scenario)

| Item | Monthly |
|---|---|
| Cloudflare Pages/Workers | $0–$25 |
| Auth (Clerk/Supabase) | $0–$50 |
| Database/storage | $0–$50 |
| Email/support | $0–$30 |
| CDN/egress | $0–$100 |
| Payments (Stripe fees) | 2.9% + $0.30 |
| Legal/accounting | $200–$500 |
| Total before salaries | $250–$750 |

### Appendix J — Sample dataset licensing checklist

- [ ] Source and author identified.
- [ ] License permits training and redistribution (CC0, CC-BY, Apache-2.0, MIT).
- [ ] Attribution text prepared.
- [ ] No personal data without consent.
- [ ] No copyrighted characters/brands in sample images.
- [ ] Dataset card with limitations and intended use.
- [ ] Hash and version recorded.

### Appendix K — Evidence base and confidence

This plan distinguishes verified platform facts from product estimates. The table below records what is known, what is assumed, and what must be measured in Phase 0.

| Claim | Confidence | Evidence | What remains uncertain |
|---|---|---|---|
| GitHub Pages caps published sites at 1 GB and has a ~100 GB/month soft bandwidth limit | High | GitHub Pages limits documentation | Actual rate limiting behavior at scale |
| GitHub Pages cannot set custom HTTP headers (including COOP/COEP) | High | Platform behavior; `coi-serviceworker` exists specifically for this | Whether `coi-serviceworker` works identically in every browser/version |
| WebGPU is available in Chrome/Edge 113+, Safari 26, Firefox 141+ (Windows) / 145+ (macOS Apple Silicon), Chrome Android 121+, Safari iOS 26 | High | MDN compatibility, web.dev, browser status pages | Driver/OS-specific failures; enterprise policy blocks |
| WebGPU default limits are 256 MiB per buffer and 128 MiB per storage binding | High | MDN `GPUSupportedLimits` | Adapters may expose higher limits; must request them |
| TFJS has a mature WebGL training path (`model.fit`, `tf.data`, transfer learning) | High | TFJS docs and examples | Long-term maintenance; performance on low-end devices |
| TFJS's WebGPU backend does not guarantee training support | High | TFJS WebGPU README ("Maybe… focused on inference") | When/if it improves |
| ONNX Runtime Web is inference-focused, not a training runtime | High | ONNX Runtime Web docs | Future training APIs |
| `transformers.js` + ONNX Runtime Web can run real models locally with WebGPU | High | Project docs, community reports | Model-specific operator coverage |
| Small-model backpropagation in the browser is possible | High | Piston/Sequence Toy, webgpu-torch, Burn WebGPU | Production reliability at scale |
| A 135M-parameter transformer trained at ~90 tokens/s on a 16 GB M1 Pro (Piston) | Medium | Author's benchmark, single device | Reproducibility across devices; not a product promise |
| Browser tab memory is a hard ceiling (roughly 2–4 GB desktop, less on mobile) | Medium | Anecdotal/engine behavior; device-dependent | Exact limits per browser/device; needs measurement |
| OPFS quotas are roughly 50–60% of disk, browser-dependent, and subject to eviction | Medium | MDN, WebKit/Chrome documentation | Per-browser enforcement; enterprise policies |
| Training memory is ~4–6× parameter memory for full fine-tuning with Adam | Medium | Standard ML systems heuristics | Architecture/batch-dependent; the UI should measure, not just estimate |
| MobileNetV3-Small transfer learning on 1k images takes 3–20 minutes in-browser | Low–Medium | Extrapolated from TFJS demos and hardware | Must be benchmarked in Phase 0 |
| Users will accept local training if the first model takes <10 minutes | Low | Product hypothesis | Validate with 20–30 usability tests |
| A game-engine UX improves retention vs. a wizard | Low | Design hypothesis; ComfyUI/Unity analogies | A/B test after launch |
| ONNX can represent every v1 layer faithfully | Medium | ONNX operator spec | Numerical parity and metadata conventions need tests |
| YOLO's AGPL license is an adoption risk for a permissive open-source core | High | Ultralytics licensing | Legal review for any bundled model |

**Research method:** platform claims were checked against official docs (GitHub, MDN, TFJS, ONNX Runtime, Burn). Market claims were checked against product pages and public comparisons. Performance numbers are explicitly estimates until Phase 0 benchmarks replace them. When a claim could not be verified, it is labeled as a hypothesis rather than stated as fact.

---

## Closing note

The hardest part of this product is not the UI or the training loop. It is **honesty about scale**. The browser is a miraculous delivery vehicle for small models, and a terrible place to train large ones. Forge wins if it becomes the best place to go from "I have a few hundred examples" to "I have a model that works, and I can prove it" — quickly, privately, and without asking anyone's permission.

Build the ten-minute demo first. Everything else is a feature.
