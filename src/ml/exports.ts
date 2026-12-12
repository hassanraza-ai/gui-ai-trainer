import { strToU8, zipSync } from 'fflate';
import { datasetHash } from '../data/dataset';
import type { Checkpoint } from '../data/db';
import { reproducibility } from '../data/bundle';
import { APP_VERSION, SCHEMA_VERSION, isDetection, isRegression, isSegmentation, isPose, taskNames, type Project, type Run } from '../domain';
import spectrumSource from '../audio/spectrum.mjs?raw';
import { classification, regression } from './metrics';
import { checkpointWeights, toOnnx } from './onnx';
import { requiresCustomTransform } from './spec';
import license from '../../LICENSE?raw';
import { backboneBytes, backbones } from './backbones';
import { pytorchFiles } from './pytorch';
import { detectionMetrics } from '../detection/metrics';
import { maskMetrics } from '../segmentation/masks';
import { poseMetrics } from '../pose/points';
import { textAsset, textModelFile, textSource, textTokenizerFile } from '../text/format';
import embeddingSource from '../text/embedding.mjs?raw';
import tokenizerLicense from '../../node_modules/@huggingface/tokenizers/LICENSE?raw';
import tokenizerUrl from '../../node_modules/@huggingface/tokenizers/dist/tokenizers.mjs?url';

export async function textModelFiles(): Promise<Record<string, Uint8Array>> {
  const [model, tokenizer] = await Promise.all([textAsset(textModelFile), textAsset(textTokenizerFile)]);
  return {
    [textModelFile]: new Uint8Array(model), [textTokenizerFile]: new Uint8Array(tokenizer),
    'minilm-LICENSE.txt': strToU8(license), 'minilm-NOTICE.txt': strToU8(`Quantized MiniLM encoder and tokenizer from Xenova and the Sentence Transformers contributors.\nApache-2.0.\nSource: ${textSource}\n`),
  };
}

export async function textBrowserFiles() {
  const response = await fetch(tokenizerUrl);
  if (!response.ok) throw new Error('Could not prepare the tokenizer runtime.');
  return { ...await textModelFiles(), 'forge-embedding.mjs': strToU8(embeddingSource), 'tokenizers.mjs': new Uint8Array(await response.arrayBuffer()),
    'tokenizers-LICENSE.txt': strToU8(tokenizerLicense) };
}

const text = (value: unknown) => strToU8(JSON.stringify(value, null, 2));
const zip = (files: Record<string, Uint8Array>) => new Uint8Array(zipSync(files, { level: 0 }));
export type ExportType = 'tfjs' | 'onnx' | 'pytorch' | 'card' | 'repro';
export const extensions: Record<ExportType, string> = { tfjs: '-tfjs.zip', onnx: '.onnx', pytorch: '-pytorch.zip', card: '-model-card.md', repro: '-reproducibility.zip' };

export function tfFiles(run: Run, checkpoint: Checkpoint, backbone?: ArrayBuffer): Record<string, Uint8Array> {
  const tensors = checkpointWeights(checkpoint);
  const bytes = new Uint8Array(tensors.reduce((sum, tensor) => sum + tensor.values.byteLength, 0));
  let offset = 0;
  for (const tensor of tensors) {
    bytes.set(new Uint8Array(tensor.values.buffer), offset);
    offset += tensor.values.byteLength;
  }
  return {
    ...(backbone ? { 'backbone.onnx': new Uint8Array(backbone) } : {}),
    'weights.bin': bytes,
    ...(run.preprocess?.kind === 'audio' ? { 'forge-spectrum.mjs': strToU8(spectrumSource) } : {}),
    'model.json': text({
      format: 'layers-model', generatedBy: `Forge ${APP_VERSION}`, convertedBy: null, modelTopology: checkpoint.topology,
      weightsManifest: [{ paths: ['weights.bin'], weights: tensors.map(({ name, shape }) => ({ name, shape, dtype: 'float32' })) }],
    }),
    'preprocess.json': text({ task: run.task, labels: run.labels.map(label => label.name), ...run.preprocess }),
    'README.md': strToU8((run.preprocess?.kind === 'pose' ? '# Forge pose export\n\nResize RGB images to 224 × 224 without cropping and scale values to [0, 1]. Run backbone.onnx and feed spatial_features into the head. The output holds normalized x, y pairs in landmark order.\n\n' : run.preprocess?.kind === 'segmentation' ? '# Forge semantic segmentation export\n\nResize RGB images to 224 × 224 without cropping. Pass the spatial_features output of backbone.onnx to model.json. The model returns a flattened 28 × 28 grid of class logits with background first.\n\n' : run.preprocess?.kind === 'detection' ? '# Forge detector export\n\nResize RGB images to 224 × 224 without cropping. Use the spatial_features output of backbone.onnx as the head input. The head returns raw objectness, relative center, square-root width and height, and class logits per anchor in a 7 × 7 grid.\n\n' : backbone ? '# Forge TensorFlow.js transfer learning export\n\nUse ONNX Runtime to run backbone.onnx. Its input is named input and has shape [batch, 224, 224, 3]. Pass RGB values in [0, 1] after center cropping and resizing. Feed the features output to the TensorFlow.js model.\n\n' : '# Forge TensorFlow.js export\n\n') + 'Serve these files over HTTP and load model.json with tf.loadLayersModel(). Image inputs are channels-last RGB, center-cropped and scaled to [0, 1]. Use preprocess.json for input dimensions, tabular normalization and target scaling. Audio models include forge-spectrum.mjs for decoding and log-mel preprocessing.\n' +
      (requiresCustomTransform(run) ? 'Apply customTransform or the pinned transformExtension in preprocess.json to encoded table features before passing them to the model. Keep the same feature order and width.\n' : '') +
      (run.preprocess?.kind === 'text' ? 'Text models take 384 normalized MiniLM features. Load minilm-v1.onnx in ONNX Runtime, construct a Tokenizer from minilm-v1-tokenizer.json and call embedText from forge-embedding.mjs with the tokenizer, Tensor constructor and ONNX session.\n' : '')),
  };
}

export function modelCard(project: Project, run: Run) {
  const esc = (value: string) => value.replace(/[\r\n]+/g, ' ').replace(/[<>]/g, '');
  const result = run.predictions ?? [];
  const measured = run.evaluatedOn ?? 'latest epoch preview';
  const regressionMetrics = isRegression(run.task) && result.length ? regression(result) : undefined;
  const masks = isSegmentation(run.task) && result.length ? maskMetrics(result, run.labels.length) : undefined;
  const detectorMetrics = isDetection(run.task) && result.length ? detectionMetrics(result.map(item => ({ predicted: item.objects ?? [], expected: item.truth ?? [] })), run.labels.length) : undefined;
  const pose = isPose(run.task) && result.length ? poseMetrics(result, run.labels.length) : undefined;
  const classMetrics = !isPose(run.task) && !isSegmentation(run.task) && !isDetection(run.task) && !isRegression(run.task) && result.length ? classification(result, run.labels.length, run.task === 'image-multilabel') : undefined;
  const score = pose?.pck != null ? `PCK@0.10 ${(100 * pose.pck).toFixed(1)}%` : masks?.meanIou != null ? `Mean foreground IoU ${(100 * masks.meanIou).toFixed(1)}%` : detectorMetrics?.map != null ? `mAP@0.50–0.95 ${(100 * detectorMetrics.map).toFixed(1)}%` : regressionMetrics ? `MAE ${regressionMetrics.mae.toFixed(3)}, RMSE ${regressionMetrics.rmse.toFixed(3)}` : classMetrics ?
    `Accuracy ${(classMetrics.accuracy * 100).toFixed(1)}%, macro F1 ${(100 * classMetrics.macroF1).toFixed(1)}%` : 'No evaluation recorded.';
  return [
    `# ${esc(project.name)} — model card`, '', '## Intended use', '', esc(project.description) || `${taskNames[run.task]} on data similar to the training examples.`, '',
    '## Model and data', '', `- Architecture: ${esc(run.model.name)}`, `- Checkpoint: epoch ${run.bestEpoch ?? run.checkpoint}`,
    `- Dataset snapshot SHA-256: \`${run.datasetHash}\``, `- Labels: ${run.labels.map(label => esc(label.name)).join(', ') || 'Numeric output'}`, '',
    '## Evaluation', '', `- Split: ${measured}`, `- Evaluated examples: ${result.length}`, `- Result: ${score}`, '',
    '## Limitations', '', 'Performance depends on label quality and how closely new inputs match the training data. Review the evaluation results for each group and class before using this model.', '',
    '## Reproduce', '', `- Forge: ${APP_VERSION}`, `- Backend: ${run.backend ?? 'Unknown'}`,
    `- Random seed: ${run.config.seed}`, `- Optimizer: ${run.config.optimizer}`, `- Learning rate: ${run.config.learningRate}`,
    `- Batch size: ${run.config.batchSize}`,
    ...(run.forkedFrom ? [`- Starting weights: ${esc(run.forkedFrom.name)}, epoch ${run.forkedFrom.epoch}`] : []),
    '', '## License and provenance', '',
    ...(isDetection(run.task) || isSegmentation(run.task) || isPose(run.task) ? [`Frozen spatial MobileNetV3-Small encoder: ${backbones['mobilenet-v3-small'].source} (Apache-2.0).`, ''] : []),
    ...(requiresCustomTransform(run) ? ['The model requires the custom table transform stored in its preprocessing manifest.', ''] : []),
    ...(run.model.backbone ? [`Frozen ImageNet-1k backbone: ${backbones[run.model.backbone].source} (Apache-2.0).`, ''] : []),
    ...(run.preprocess?.kind === 'text' ? [`Frozen English MiniLM encoder: ${textSource} (Apache-2.0). The encoder uses the first 126 WordPieces.`, ''] : []),
    'Review the rights for the training data and intended use before distributing this model. The project owner sets the model license.', '',
  ].join('\n');
}

export function backboneNotices(run: Run): Record<string, Uint8Array> {
  const pretrained = isDetection(run.task) || isSegmentation(run.task) || isPose(run.task) ? 'mobilenet-v3-small' : run.model.backbone;
  if (!pretrained) return {};
  const info = backbones[pretrained];
  return {
    'backbone-LICENSE.txt': strToU8(license),
    'backbone-NOTICE.txt': strToU8(`Original ImageNet-1k weights and model from timm contributors.\nSource: ${info.source}\nLicense: Apache-2.0.\nForge removed the classifier and converted the frozen feature extractor to ONNX.\n`),
  };
}

export async function completeOnnx(run: Run, checkpoint: Checkpoint) {
  const backbone = await exportBackbone(run);
  return toOnnx(run, checkpoint, backbone ? { bytes: backbone, license } : undefined);
}

export async function exportBackbone(run: Run) {
  if (run.preprocess?.kind === 'detection' || run.preprocess?.kind === 'segmentation' || run.preprocess?.kind === 'pose') {
    const { detectorBackboneBytes } = await import('../detection/spatial');
    return (await detectorBackboneBytes(document.baseURI, run.preprocess.kind !== 'detection')).buffer;
  }
  return run.model.backbone ? backboneBytes(run.model.backbone) : undefined;
}

export async function exportModel(type: ExportType, project: Project, run: Run, checkpoint: Checkpoint) {
  const backbone = type === 'tfjs' || type === 'pytorch' ? await exportBackbone(run) : undefined;
  switch (type) {
    case 'tfjs': return zip({ ...tfFiles(run, checkpoint, backbone), ...backboneNotices(run), ...(run.preprocess?.kind === 'text' ? await textBrowserFiles() : {}) });
    case 'onnx': return completeOnnx(run, checkpoint);
    case 'pytorch': return zip({ ...pytorchFiles(run, checkpoint, backbone), ...backboneNotices(run), ...(run.preprocess?.kind === 'text' ? await textModelFiles() : {}) });
    case 'card': return modelCard(project, run);
    case 'repro': {
      const currentHash = await datasetHash(project);
      const matches = currentHash === run.datasetHash;
      return zip({
        'run.json': text(reproducibility(project, run)),
        'project.json': text({
          version: 1, schemaVersion: SCHEMA_VERSION, name: project.name, task: run.task, model: run.model, config: run.config,
          labels: run.labels, augment: run.augment, columns: matches ? project.columns : undefined, target: matches ? project.target : undefined,
        }),
        'dataset.json': text({
          hash: run.datasetHash, matchesLocalDataset: matches,
          samples: matches ? project.samples.map(({ hash, split, excluded }) => ({ hash, split, excluded: Boolean(excluded) })) : undefined,
        }),
        'environment.json': text({
          forgeVersion: APP_VERSION, schemaVersion: SCHEMA_VERSION, backend: run.backend ?? null,
          exportingBrowser: typeof navigator === 'undefined' ? null : navigator.userAgent,
          recordedAt: run.createdAt,
        }),
        'model-card.md': strToU8(modelCard(project, run)),
        'README.md': strToU8('Run settings and metrics are in run.json. The dataset manifest lists content hashes and splits when the local dataset matches the run. Keep the original project backup to reproduce the run with its data. The environment lists the reported training backend and the browser that exported this bundle.\n'),
      });
    }
  }
}
