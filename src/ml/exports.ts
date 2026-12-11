import { strToU8, zipSync } from 'fflate';
import type { Checkpoint } from '../data/db';
import { reproducibility } from '../data/bundle';
import { APP_VERSION, isRegression, taskNames, type Project, type Run } from '../domain';
import { classification, regression } from './metrics';
import { checkpointWeights, toOnnx } from './onnx';
import { pytorchFiles } from './pytorch';

const text = (value: unknown) => strToU8(JSON.stringify(value, null, 2));
const zip = (files: Record<string, Uint8Array>) => new Uint8Array(zipSync(files, { level: 0 }));
export type ExportType = 'tfjs' | 'onnx' | 'pytorch' | 'card' | 'repro';
export const extensions: Record<ExportType, string> = { tfjs: '-tfjs.zip', onnx: '.onnx', pytorch: '-pytorch.zip', card: '-model-card.md', repro: '-reproducibility.zip' };

export function tfFiles(run: Run, checkpoint: Checkpoint) {
  const tensors = checkpointWeights(checkpoint);
  const bytes = new Uint8Array(tensors.reduce((sum, tensor) => sum + tensor.values.byteLength, 0));
  let offset = 0;
  for (const tensor of tensors) {
    bytes.set(new Uint8Array(tensor.values.buffer), offset);
    offset += tensor.values.byteLength;
  }
  return {
    'weights.bin': bytes,
    'model.json': text({
      format: 'layers-model', generatedBy: `Forge ${APP_VERSION}`, convertedBy: null, modelTopology: checkpoint.topology,
      weightsManifest: [{ paths: ['weights.bin'], weights: tensors.map(({ name, shape }) => ({ name, shape, dtype: 'float32' })) }],
    }),
    'preprocess.json': text({ task: run.task, labels: run.labels.map(label => label.name), ...run.preprocess }),
    'README.md': strToU8('# Forge TensorFlow.js export\n\nServe these files over HTTP and load model.json with tf.loadLayersModel(). Image inputs are channels-last RGB, center-cropped and scaled to [0, 1]. Use preprocess.json for input dimensions, tabular normalization and target scaling.\n'),
  };
}

export function modelCard(project: Project, run: Run) {
  const esc = (value: string) => value.replace(/[\r\n]+/g, ' ').replace(/[<>]/g, '');
  const result = run.predictions ?? [];
  const measured = run.evaluatedOn ?? 'latest epoch preview';
  const regressionMetrics = isRegression(run.task) && result.length ? regression(result) : undefined;
  const classMetrics = !isRegression(run.task) && result.length ? classification(result, run.labels.length, run.task === 'image-multilabel') : undefined;
  const score = regressionMetrics ? `MAE ${regressionMetrics.mae.toFixed(3)}, RMSE ${regressionMetrics.rmse.toFixed(3)}` : classMetrics ?
    `Accuracy ${(classMetrics.accuracy * 100).toFixed(1)}%, macro F1 ${(100 * classMetrics.macroF1).toFixed(1)}%` : 'No evaluation recorded.';
  return [
    `# ${esc(project.name)} — model card`, '', '## Intended use', '', esc(project.description) || `${taskNames[run.task]} on data similar to the training examples.`, '',
    '## Model and data', '', `- Architecture: ${esc(run.model.name)}`, `- Checkpoint: epoch ${run.bestEpoch ?? run.checkpoint}`,
    `- Dataset snapshot SHA-256: \`${run.datasetHash}\``, `- Labels: ${run.labels.map(label => esc(label.name)).join(', ') || 'Numeric output'}`, '',
    '## Evaluation', '', `- Split: ${measured}`, `- Evaluated examples: ${result.length}`, `- Result: ${score}`, '',
    '## Limitations', '', 'Performance depends on label quality and how closely new inputs match the training data. Review the evaluation results for each group and class before using this model.', '',
    '## Reproduce', '', `- Forge: ${APP_VERSION}`, `- Backend: ${run.backend ?? 'Unknown'}`,
    `- Random seed: ${run.config.seed}`, `- Optimizer: ${run.config.optimizer}`, `- Learning rate: ${run.config.learningRate}`,
    `- Batch size: ${run.config.batchSize}`, '', '## License and provenance', '',
    'Review the rights for the training data and intended use before distributing this model. The project owner sets the model license.', '',
  ].join('\n');
}

export function exportModel(type: ExportType, project: Project, run: Run, checkpoint: Checkpoint) {
  switch (type) {
    case 'tfjs': return zip(tfFiles(run, checkpoint));
    case 'onnx': return toOnnx(run, checkpoint);
    case 'pytorch': return zip(pytorchFiles(run, checkpoint));
    case 'card': return modelCard(project, run);
    case 'repro': return zip({
      'run.json': text(reproducibility(project, run)),
      'model-card.md': strToU8(modelCard(project, run)),
      'README.md': strToU8('The dataset snapshot hash in run.json identifies the data used for this run. Archive the original project separately to retain the data.\n'),
    });
  }
}
