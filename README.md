# Forge 3.0 — GUI AI Trainer

Forge is a local-first studio for building, training, evaluating, and exporting small machine-learning models in a browser.

**[Open Forge](https://hassanraza-ai.github.io/gui-ai-trainer/)** · **[Product and roadmap](PLAN.md)** · **[Release verification](docs/beta-verification.md)**

## [Vision Trainer](https://hassanraza-ai.github.io/gui-ai-trainer/#vision)

**Ubuntu** · Open Window setup, start with Lite, draw your regions and download the Linux trainer. [Read the setup guide](linux/forge3/README.md) for an isolated practice window, compatible Xorg games and the Wayland limits. The browser offers preview and configuration. Desktop training runs locally in the companion.

**Play without installing anything** · Open Practice library. Watch the trained agent or take over with arrow keys or touch. Six short simulations cover flight, platform jumps, parking, football, survival and depth navigation. In the racing and brick games, choose Play trained starter for the fitted agent. Reset or save existing work before replacing your agent.

![The six original practice simulations](docs/forge-3/library.svg)

Use `npm run train:games` to regenerate the published starter tables. Each new exercise uses 900 seeded Q-learning episodes, with a separate 32-start evaluation. Circuit and Reactor use 60 practice runs. These small simulations measure specific skills. They do not predict performance on an external game.

[3.0 plan](docs/forge-3/README.md) · [Linux controls](linux/forge3/README.md) · [Verification workflow](https://github.com/hassanraza-ai/gui-ai-trainer/actions/workflows/pages.yml)

## Other studio features

- **[Open Game Lab](https://hassanraza-ai.github.io/gui-ai-trainer/#games)** to race, play a brick arena or hand control to an agent. [Try the local controller on your own HTML game](docs/game-lab/LIVE.md). The course builder and previous examples are in Step lab.

- **On an older laptop or phone**, open Flower classifier → Train → Ultra Lite. This chooses CPU, batch one, up to three epochs and pause when hidden. Lite allows up to four examples per batch and six epochs. Both preserve your architecture, examples and earlier runs. Use Undo to restore the previous settings. The original mobile training limits still apply.
- **Hardware and benchmark** runs a short CPU probe in a dedicated worker. Download a local report to compare runs on the same device. Tracked tensors are sampled at epoch boundaries. They exclude the browser, other programs and some backend allocations. WebGPU API presence alone says little about training performance.
- **Design → Layer costs** shows the input, output, parameter count, approximate operations and batch output memory at each layer. Check for large hidden layers before increasing the batch.
- **Evaluate → Robustness check** tests numeric input changes on a fixed sample of up to 64 validation rows. Check accuracy for classifiers and mean absolute error for regression. Try different noise levels before opening the held-out test set.
- **Inspect model file** is available from the workspace and search commands. The local inspector reads bounded metadata for ONNX, TensorFlow.js, Keras JSON, Safetensors, PEFT and Your Own AI JSON. It recognizes GGUF and TFLite headers and offers guidance for other containers. It never loads foreign code or follows external weight URLs. A recognized file may still need conversion or a separate runtime.
- **Ship → Verify ONNX export** runs a tabular checkpoint and its generated export on the same three feature vectors. It compares TensorFlow.js CPU and ONNX Runtime Web with an absolute tolerance of 0.0001. Check real examples separately to validate preprocessing and generalization.

[Modular release plan](docs/forge-2/README.md) · [Verification guide](docs/forge-2/verification.md)

## Train a first model

1. Open **Shape sorter** for images or **Flower classifier** for CSV data. The templates generate examples locally.
2. Open **Train** and select **Train model**. The model runs in a dedicated worker. Loss, validation scores, and checkpoints appear by epoch.
3. Open **Evaluate** to inspect predictions, confidence calibration, and classification errors. For binary and multi-label models, use **Threshold tuning** to measure precision and recall for a selected label. Use **Compare with** to compare checkpoints on the same examples. Select **Evaluate test split** to evaluate the held-out examples.
4. Open **Play** and select **Try an example**, or provide your own input. Local convolutional image models offer **Show Grad-CAM** to highlight regions that contributed to the predicted class. [Grad-CAM paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf)
5. Open **Ship** to download ONNX, TensorFlow.js, or PyTorch files. Download a `.forja` backup to keep your dataset and checkpoints.

Forge supports single-label and multi-label image classification, tabular classification, and tabular regression. Select **New project** to start from your own images or a CSV, TSV, JSONL, or Parquet table. Use one object with simple column values per JSONL line or flat columns in Parquet. With an image folder import, the immediate parent folder names the label. Split locks preserve membership when you apply a new split. The Play view accepts camera frames and images or individual tabular values.

In Play, save example inputs and expected outputs with **Save as test**. Select a baseline under **Compare tests with**, then run the suite to see which examples regressed, passed after a fix, or changed output.

In a tabular project, open **Data → Tabular preprocessing** to standardize a numeric column or encode a categorical column with one-hot inputs or an ordinal code. **Preview encoding** shows the settings fitted from the training rows and the resulting input count. Checkpoints carry their fitted settings for Play, Compute Bridge, and exported demos. In Evaluate, measure permutation importance to see how shuffling each input column changes validation accuracy or MAE. For a tabular classifier with two or more numeric features, use **Evaluate → Decision boundary** to plot how its predicted class changes as those features vary. To inspect convolution weights, open **Evaluate → Convolution filters** and choose a layer, input channel, and filter. **Advanced loss landscape** in Evaluate plots a tabular checkpoint’s validation loss as its first dense kernel varies.

To continue from an existing checkpoint with a new optimizer or learning rate, change the settings in **Train**, select the parent run in **Run history**, and choose **Fork best checkpoint**. Forge starts a separate run with the same dataset, architecture, and fitted preprocessing. The new run records its starting checkpoint in project backups and model cards.

## Reinforcement learning

Open **Grid-world lab** from the workspace and choose a maze or penalty crossing. Train a Q-learning policy with a fixed seed, watch the reward history, and replay the resulting route. **Policy JSON** exports the environment, seed, and learned Q-values in row-major cell order with actions up, right, down, and left.

## AutoML

In **Train → AutoML**, configure 8–20 sequential trials and a time budget. The first trial uses the current settings. Later trials sample the learning rate, layer width, dropout, and enabled image augmentation strength. Forge ranks saved checkpoints by validation loss. You can switch editor modes during a search, pause or cancel it, and apply the best settings for a new run. Frozen pretrained backbones stay frozen during search.

## Transfer learning

In an image project, select **MobileNetV3-Small** or **EfficientNet-Lite0** in **Design → Architecture**. Both presets decode 224 × 224 RGB images, run a frozen ImageNet-1k backbone locally, and train an editable TensorFlow.js head. They work with single-label and multi-label projects. Image augmentation uses one seeded variant per training example so the browser can reuse embeddings between epochs.

Forge downloads the selected weights and ONNX Runtime Web on first use and caches them for offline use. The ONNX export combines the backbone and head. The TensorFlow.js and PyTorch archives include both stages and their licenses. See the [backbone sources and license](public/backbones/NOTICE.txt).

## Detection datasets

Create an **Object detection** project. Add classes in Data, open an image, and drag to draw bounding boxes. Select a box to resize it or edit its coordinates. Use the number keys to switch classes and **Mark as background** to review an image without objects.

The **Detection dataset formats** panel imports and exports ZIP archives with images, boxes, and dataset splits. It supports COCO bounding-box JSON, YOLO detection labels, and Pascal VOC XML. COCO crowd regions are omitted. Pascal VOC exports round coordinates to whole pixels. [COCO format](https://cocodataset.org/#format-data) · [YOLO format](https://docs.ultralytics.com/datasets/detect/) · [Pascal VOC](http://host.robots.ox.ac.uk/pascal/VOC/)

Use **Train** to fit a convolutional detection head on spatial features from frozen MobileNetV3-Small. The detector supports up to 700 reviewed images per training or evaluation job and up to three objects centered in each grid cell. **Evaluate** shows per-class AP and mAP at IoU thresholds from 0.50 through 0.95. The displayed results use up to 250 examples from the selected split. **Play** overlays boxes and filters them by confidence.

ONNX combines the frozen encoder and trained head. The TensorFlow.js and PyTorch archives include both stages. Detector exports return grid logits with their input and decoding conventions in the model metadata or README. [MobileNetV3 source](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k)

## Semantic segmentation

Create a **Semantic segmentation** project, add foreground classes, and open each image in Data. Click around an object and choose **Close polygon**. Review empty scenes with **Mark as background**. Forge uses those masks to train a decoder on two frozen MobileNetV3 feature scales connected by an upsampling and skip connection.

Evaluate reports foreground IoU and Dice, pixel accuracy, and per-class scores on the selected split. Use Play to view predictions or Ship to export the checkpoint. The static playground exports an offline-capable image preview with the checkpoint. Masks have a 28 × 28 grid, so narrow or distant objects may need tighter input images. ONNX combines the frozen encoder and decoder and returns grid logits with background first.

## Pose estimation

Create a **Pose estimation** project for images of one subject. Add your own landmarks or load the body landmark names in Data. Select a landmark and tap its position on the image, or enter its coordinates. Hidden landmarks can stay unmarked. Train fits a coordinate head on the frozen spatial MobileNetV3 encoder.

Evaluate shows per-landmark PCK and mean error on the selected split. PCK@0.10 uses a tolerance of 10% of the resized image diagonal. Play shows the predicted landmarks on the input. The fused ONNX model returns normalized x, y pairs in landmark order. TensorFlow.js, PyTorch, mobile, and Gradio exports also support pose checkpoints.

## Audio classification and keyword spotting

Open the **Sound classifier** template to train on synthetic tones. For speech or other sounds, create an **Audio classification** or **Keyword spotting** project, then upload labeled files or record examples. Keyword datasets should include a background class and examples from multiple speakers or recording environments.

Forge keeps the first second of each clip, mixes it to mono at 16 kHz, and pads shorter clips with silence. Inspect the waveform and log-mel spectrogram in Data, then train and listen in Play. The keyword view scores one-second microphone windows and shows an adjustable confidence threshold. File formats such as WAV and MP3 are decoded by the browser. The exported PyTorch CLI accepts mono 16 kHz PCM WAV, and the ONNX model expects a `[batch, 32, 64, 1]` log-mel tensor.

## Text classification

Open **Topic classifier** to try the sample data, or create a **Text classification** project and paste examples or import TXT, CSV, TSV, or JSONL. CSV, TSV, and JSONL need `text` and `label` fields. Forge runs the frozen, English-language MiniLM encoder in a worker and trains an editable head on its 384-value embeddings. It uses the first 126 WordPieces of each input. The pretrained files are cached after first use. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

Text and tabular projects can also import a slice from the Hugging Face Dataset Viewer. In Data, open **Hugging Face dataset**, select the subset and split, and preview up to 100 rows. Forge imports scalar fields and assigns local splits. [Dataset Viewer API](https://huggingface.co/docs/dataset-viewer/en/rows)

Play and the static playground accept raw text. The TensorFlow.js and PyTorch bundles include the encoder and tokenizer. A standalone ONNX download exports the head and expects a 384-value normalized MiniLM embedding.

The development and production build scripts download and verify the pinned MiniLM files on first use. The deployed app serves those files from its own origin.

## Compute Bridge

Open **Train → Compute Bridge** to download a Colab notebook and a training package. Upload the notebook to Colab, select a GPU runtime if one is available, and run its cells. The file chooser in the notebook uploads the `.forge-job` package to that runtime. The package contains the training and validation examples, training settings, class names, and any selected frozen backbone. Keep the held-out test set in Forge.

For Kaggle, choose **Kaggle** as the notebook runtime and download the notebook and its training ZIP. Upload the ZIP as a private Kaggle dataset and attach it with **Add Input**. Import the notebook, run its cells, and download `forge-run.forge-result` from the notebook output. [Kaggle datasets](https://www.kaggle.com/docs/datasets) · [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)

For managed GPU or CPU training, choose **Hugging Face Jobs** and enter a personal Hugging Face token with dataset write and Jobs permissions. Forge shows the provider's hardware price and asks before it uploads or launches a paid job. The job runs from an isolated private dataset and writes the result there. Forge saves the job link locally for status and result retrieval. You can stream logs in Forge or open them in Hugging Face. Delete the job dataset in Hugging Face when you no longer need it. [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-configuration)

Download the resulting `.forge-result` file and import it through **Train → Compute Bridge** in the original project. The run appears alongside local runs and works in Evaluate, Play, and Ship. Keep the original dataset and split assignments until the result has been imported.

### Language model LoRA

Open **LoRA fine-tuning** from the workspace or search commands. Import a JSONL file with one unique `prompt` and `completion` per line. You can assign `train`, `val`, or `test` to each line, or let Forge create a seeded split. Download the job and notebook, then upload the job when prompted in Colab. The job includes training and validation records. Test records stay in the source JSONL file.

Choose **Browser WebGPU** in LoRA fine-tuning to adapt the output projection of a pinned TinyStories-1M model. Forge runs the frozen model in ONNX Runtime Web and optimizes the two adapter matrices on WebGPU. The training report compares completion-token loss on the same validation samples. Download the adapter ZIP, reopen it in **Browser WebGPU**, and compare a story continuation with and without the adapter. The browser adapter targets TinyStories and uses its own ZIP format. The base checkpoint and tokenizer are fetched on first use. [TinyStories ONNX checkpoint](https://huggingface.co/onnx-community/TinyStories-1M-ONNX/tree/b873615e9ceb8f2cdb6c14a90641c99052fa4a7f) · [Model license](public/backbones/tinystories-NOTICE.txt)

The notebook uses PEFT and a pinned SmolLM2-135M-Instruct base model. Its loss covers the completion tokens. The output ZIP contains the adapter configuration, Safetensors weights, and training measurements. Import the ZIP in Forge to compare validation loss before and after training. Extract the two adapter files to a folder and use PEFT to load the adapter on the pinned base revision in the metrics file. [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [PEFT checkpoints](https://huggingface.co/docs/peft/developer_guides/checkpoint)

To ship a standalone quantized model, choose **Download GGUF conversion notebook** and upload the adapter ZIP when its file chooser opens. The notebook merges the adapter into the same base revision and returns a Q8_0 GGUF file. [llama.cpp converter](https://github.com/ggml-org/llama.cpp/blob/a7a98e0fffed794396b3fbad4dcdbbc184963645/convert_hf_to_gguf.py)

To run locally, extract `train_lora.py` and `requirements.txt` from the job and install the requirements. Run `python train_lora.py project.forge-lora --device auto`. The runner downloads the base model on its first use and supports CPU and CUDA.

### GitHub experiments

Use **Ship → Publish a GitHub experiment** to record an architecture, settings, and run measurements in `forge/project.json` on a new branch. An optional draft pull request makes experiments reviewable in GitHub. Use a fine-grained token with Contents write permission and Pull requests write permission when opening a draft. Branch creation follows the selected repository's rules. [GitHub REST API permissions](https://docs.github.com/en/rest/authentication/permissions-required-for-fine-grained-personal-access-tokens)

Use **Import a GitHub experiment** from the workspace to open the saved settings as a new local project. To version a small dataset and its checkpoints with the experiment, select **Include a full project backup** before publishing. The branch receives a `forge/project.forja` backup of up to 32 MB. To recover its examples and weights, choose **Restore dataset and checkpoints** during import. [GitHub Git blob API](https://docs.github.com/en/rest/git/blobs)

For a larger backup, install Git LFS and run `npm run forja -- lfs-stage --project trained.forja --repo /path/to/your/checkout`. The command verifies the archive and stages `forge/lfs-project.forja` with its attributes. Commit and push the staged files on your experiment branch. On another checkout, use `git lfs pull` and open the materialized backup with **Import project**. [Configure Git LFS on GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage)

To attach a standalone model to an existing GitHub Release, download ONNX from **Ship** and use `npm run forja -- publish-release --model model.onnx --repo owner/repository --tag v1.0.0`. Authenticate the GitHub CLI with a token that has Contents write access to the repository. GitHub retains any asset already using that name. [GitHub Release assets](https://docs.github.com/en/rest/releases/assets)

### Hugging Face model repositories

Publish the selected checkpoint from **Ship → Publish to Hugging Face** using an existing model repository and a write token. Declare the model and training data licenses in the publish dialog. Forge adds the ONNX model, model card, and restorable checkpoint to the repository's `forge/` folder. Training examples, saved test cases, and individual predictions stay in the local project. Tokens are used for the current request and cleared afterwards.

From the workspace, use **Import from Hugging Face** to open the published checkpoint as a local project. Add a read token for private repositories. [Hugging Face access tokens](https://huggingface.co/docs/hub/security-tokens)

For a text or tabular project, choose **Ship → Publish dataset to Hugging Face** to publish labeled training and validation examples to an existing dataset repository. Forge keeps the held-out split local and writes data files and a card with the selected license. The link points to the published Git revision. [Dataset split configuration](https://huggingface.co/docs/hub/datasets-data-files-configuration)

In **Ship → Reproducibility bundle**, export the run settings, metrics, model card, dataset hash manifest, and environment details. The manifest includes individual content hashes and splits when the current project matches the dataset used during training.

### Static playground

Download the static playground from Ship and serve its files from an HTTPS host. The ZIP includes an `embed.mjs` script and a `<forja-playground>` example in its README. Use the component to run the model in an embedded browser view with optional camera input for images.

### Gradio demo

Use **Ship → Download Gradio demo** to package a selected checkpoint as a runnable app. The archive includes `app.py`, the ONNX model, preprocessing files, and requirements. Run it locally or upload the files to a Gradio Space. Hosted apps send user inputs to the hosting server for inference. [Hugging Face Spaces configuration](https://huggingface.co/docs/hub/spaces-config-reference)

### TensorFlow Lite and Core ML

In **Ship → Convert for mobile**, choose **TensorFlow Lite** or **Core ML** and download the notebook and conversion package. Run the notebook in Colab, choose the package in the upload cell, and download the resulting ZIP. It includes the model, input shapes, preprocessing files, and a validation report. Conversion packages contain the selected checkpoint without training examples.

For pretrained vision, text, and detection checkpoints, the package includes the frozen ONNX encoder separately. Feed its features into the mobile model. Core ML conversion in Linux verifies the package specification. Run the package on macOS or iOS to check predictions there. [TensorFlow Lite converter](https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter) · [Core ML packages](https://apple.github.io/coremltools/docs-guides/source/convert-to-ml-program.html)

For local Python training, extract the Python files and `requirements.txt` from the job package, install the requirements in your Python environment, and run:

```bash
python train_forge.py my-project.forge-job --device auto --output my-model.forge-result
```

The Python runner uses PyTorch for training and CPU ONNX Runtime for frozen feature extraction. Detection, segmentation, and pose packages include spatial MobileNet features and the annotations for the included splits. The result contains the best weights and recorded metrics. [Colab file controls](https://colab.research.google.com/notebooks/io.ipynb)

## Team workspaces

The optional hosted build supports team recipes, SSO via an OIDC proxy, owner/editor/viewer roles, and recipe quotas. See the [team deployment instructions](docs/team-workspaces.md).

## Template marketplace

The optional hosted marketplace publishes reviewed template packs. It uses Stripe Checkout and Connect for payments and creator transfers. See the [marketplace deployment guide](docs/marketplace.md).

## Classroom assignments

Open **Guided lessons** from the workspace or command palette for interactive exercises on classification, overfitting, data leakage, and convolutions. Each lesson links to a sample project for practice.

Open **Classroom** from the workspace. Choose a sample dataset and seed, then share the assignment link. Students open the link to create their own local project, train it, and download a classroom result from Ship. Teachers can load multiple result ZIPs in Classroom, compare validation loss, record grades locally, and download the gradebook as CSV. The result includes run settings and measurements.

## Command-line training

Use Node 22.12 or newer and install the repository dependencies with `npm ci`. The CLI trains small image classifiers from PNG or JPEG files in one folder per label. It also trains tabular classifiers and regressors from CSV, TSV, JSONL, and Parquet. New imports use a seeded 70/15/15 split. Open the resulting `.forja` backup in the editor to review the run and its held-out examples.

```sh
npm run forja -- init "Flower measurements" --task tabular-classification --target variety
npm run forja -- train --project project.json --data measurements.csv --epochs 15
npm run forja -- cross-validate --project trained.forja --folds 5 --epochs 15
npm run forja -- validate --project trained.forja
npm run forja -- export --project trained.forja --format onnx
```

Use `--output` to set a destination. Validation checks the manifest and stored asset hashes, and verifies ONNX conversion for supported checkpoints. ONNX takes preprocessed inputs. Read the checkpoint's `preprocess` manifest for feature order, scaling, and label order.

Cross-validation trains a fresh tabular model and fits preprocessing separately for each fold. Held-out test rows stay outside every fold. The JSON report contains per-fold accuracy or MAE, the mean, and the sample standard deviation.

## Dataset versions

Use **Data → Save dataset version** to record the current dataset hash. Compare any two of the last 12 saved versions for added and removed examples, annotation changes, and split changes. Forge project backups carry the version history, including hashes for examples removed since a snapshot.

In **Data → Dataset splits**, expand **Counts by label** to see how each class is represented. **Dataset health** can filter images by unusual dimensions and lets you inspect or exclude near-duplicates that cross label or split boundaries.

## Mobile authoring

On a narrow screen, the editor keeps mode and undo controls in view while you scroll. In **Data → Camera**, capture one image or take a five-frame burst. Forge opens the first imported frame for annotation. In the image library, **Previous example** and **Next example** keep you in the current search or filter while you label a set of images.

Phones and tablets can train a tabular MLP with up to 5,000 rows, 100,000 parameters, and a batch size of 16. Use a desktop or **Train → Compute Bridge** for larger models. AutoML runs on desktop browsers.

## Browser support

The training worker tries TensorFlow.js WebGL and falls back to CPU. Camera access and durable storage require a secure context such as HTTPS or localhost. The production site caches the editor and worker for offline use after the first successful load. Export backups for important projects because browser storage can be cleared or evicted.

In a desktop browser with screen capture, open **Play → Demo mode → Record demo** and select the Forge tab. The recording stops after 30 seconds or when you stop sharing. Download the silent clip before leaving Demo mode.

In **Settings → Local storage**, **Export workspace data** downloads a ZIP containing all saved projects, including archived projects, and a JSON copy of local settings and job records. Extract and import individual `.forja` files to restore projects. Workspaces larger than 300 MiB can be exported as individual project backups.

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

Apache-2.0 + NO CLAUDE (see LICENSE) for the application. The five demos generate synthetic examples and do not fetch third-party datasets. You control the rights to your own datasets and exports.
