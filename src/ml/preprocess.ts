import { getAsset } from '../data/db';
import { datasetHealth, imageVector, numberValue, readRow, seeded, shuffle } from '../data/dataset';
import { isAudio, isDetection, isImage, isRegression, isSegmentation, isPose, isText, type Augment, type Feature, type Preprocess, type Project, type Sample } from '../domain';
import { elements, inputShape, memoryLimit, projectModelInfo, tableTransformSettings } from './spec';

import { readClip } from '../audio/clips';
import { logMel } from '../audio/spectrum.mjs';
import type { Extractor } from './backbone-runtime';
import type { TextEncoderSession } from '../text/minilm';
import type { DetectorExtractor } from '../detection/spatial';
import { detectionTargets, encodeDetections } from '../detection/encoding';
import { maskTargets, rasterize } from '../segmentation/masks';
import { poseLimit, poseTargets } from '../pose/points';

export type TablePrep = Extract<Preprocess, { kind: 'table' }>;
export interface Example { sample: Sample; row?: string[]; blob?: Blob; x?: Float32Array; y: number[]; mask?: number[] }

function scaling(values: number[]) {
  if (!values.length) return { mean: 0, scale: 1 };
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const scale = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length) || 1;
  if (!Number.isFinite(scale) || !Number.isFinite(mean)) throw new Error('The numeric values in this table are too large to normalize safely.');
  return { mean, scale };
}

export function featureWidth(feature: Feature) {
  return feature.kind === 'category' && feature.encoding !== 'ordinal' ? feature.values.length + 1 : 1;
}

export function fitTable(project: Pick<Project, 'target' | 'task' | 'columns'>, rows: string[][]): TablePrep {
  const features: Feature[] = project.columns.flatMap<Feature>((column, index) => {
    if (column.name === project.target) return [];
    if (column.kind === 'number') {
      const values = rows.flatMap(row => {
        const value = numberValue(row[index]);
        return value === undefined ? [] : [value];
      });
      return [{ ...column, kind: 'number', ...scaling(values) }];
    }
    const values = [...new Set(rows.map(row => row[index]?.trim()).filter(Boolean))].sort();
    if (values.length > 64) throw new Error(`The column “${column.name}” has more than 64 categories. Remove ID-like columns from the CSV.`);
    return [{ ...column, kind: 'category', values }];
  });
  const inputSize = features.reduce((sum, feature) => sum + featureWidth(feature), 0);
  if (inputSize < 1 || inputSize > 1024) throw new Error('The table needs between 1 and 1,024 encoded features.');
  let target: TablePrep['target'];
  if (isRegression(project.task)) {
    const index = project.columns.findIndex(column => column.name === project.target);
    const values = rows.flatMap(row => {
      const value = numberValue(row[index]);
      return value === undefined ? [] : [value];
    });
    target = scaling(values);
  }
  return { kind: 'table', features, inputSize, target };
}

export function tableVector(preprocess: TablePrep, values: Record<string, string>) {
  const result = new Float32Array(preprocess.inputSize);
  let offset = 0;
  for (const feature of preprocess.features) {
    if (feature.kind === 'number') {
      const value = numberValue(values[feature.name]);
      const scaled = value === undefined ? 0 : (value - feature.mean) / feature.scale;
      result[offset++] = Math.max(-1e6, Math.min(1e6, scaled));
    } else {
      const position = feature.values.indexOf(values[feature.name]?.trim());
      if (feature.encoding === 'ordinal') result[offset] = position + 1;
      else result[offset + (position < 0 ? feature.values.length : position)] = 1;
      offset += featureWidth(feature);
    }
  }
  return result;
}

export function rowValues(project: Pick<Project, 'columns'>, row: string[]) {
  return Object.fromEntries(project.columns.map((column, index) => [column.name, row[index] ?? '']));
}

export async function tableTransformCode(preprocess: TablePrep) {
  if (preprocess.transformExtension) {
    const { tableNodeSource } = await import('../data/extensions');
    return tableNodeSource(preprocess.transformExtension);
  }
  return preprocess.customTransform;
}

export function labelVector(project: Project, sample: Sample, row: string[] | undefined, preprocess: Preprocess) {
  if (preprocess.kind === 'table' && preprocess.target) {
    const raw = numberValue(row?.[project.columns.findIndex(column => column.name === project.target)]);
    if (raw === undefined) throw new Error(`“${sample.name}” has no valid numeric target.`);
    return [(raw - preprocess.target.mean) / preprocess.target.scale];
  }
  return project.labels.map(label => Number(sample.labels.includes(label.id)));
}

export async function prepare(project: Project, augment: Augment | undefined, progress: (message: string) => void, stopped: () => boolean, existing: Preprocess | undefined, encoders: { image?: Extractor; text?: TextEncoderSession; detector?: DetectorExtractor }, splitOnly?: Sample['split']) {
  const health = datasetHealth(project);
  if (health.split.train < 2) throw new Error('Add at least two labeled training examples.');
  if (health.exactLeaks) throw new Error('The same sample is in multiple splits. Resolve the reported split leak in Data.');
  const image = isImage(project.task);
  const audio = isAudio(project.task);
  const text = isText(project.task);
  const detection = isDetection(project.task);
  const segmentation = isSegmentation(project.task);
  const pose = isPose(project.task);
  const extractor = encoders.image;
  if (health.labeled.length > (image ? 5000 : 10000)) throw new Error(`Limit training to ${image ? '5,000 images' : '10,000 rows'} per run.`);
  if (!isRegression(project.task)) {
    const noTrain = project.labels.filter(label => !health.labeled.some(sample => sample.split === 'train' && sample.labels.includes(label.id)));
    if (noTrain.length) throw new Error(`Add training examples for ${noTrain.map(label => label.name).join(', ')}.`);
    if (!detection && !segmentation && !pose && project.task !== 'image-multilabel' && project.labels.length < 2) throw new Error('Add at least two classes for classification.');
  }
  const preparedSamples = health.labeled.filter(sample => splitOnly ? sample.split === splitOnly : sample.split !== 'test');
  if (detection && preparedSamples.length > 700) throw new Error('Use up to 700 reviewed images per training or evaluation split for this detector.');
  if (segmentation && preparedSamples.length > 350) throw new Error('Use up to 350 reviewed images per segmentation job.');
  if (pose && preparedSamples.length > 350) throw new Error('Use up to 350 annotated images per pose job.');
  if (pose && (project.labels.length < 1 || project.labels.length > poseLimit)) throw new Error('A pose project needs between 1 and 24 landmarks.');
  if (segmentation && project.labels.length > 16) throw new Error('A segmentation project supports up to 16 foreground classes.');
  if ((detection || segmentation) && !project.labels.length) throw new Error('Add at least one foreground class.');
  const rows = new Map<string, string[]>();
  if (!image && !audio && !text) {
    const needed = splitOnly && !existing ? health.labeled.filter(sample => sample.split === 'train' || sample.split === splitOnly) : preparedSamples;
    for (const [index, sample] of needed.entries()) {
      if (stopped()) throw new Error('Training stopped during preparation.');
      rows.set(sample.id, await readRow(sample.hash));
      if (index % 20 === 0) progress(`Reading row ${index + 1} of ${needed.length}`);
    }
  }
  const preprocess: Preprocess = existing ?? (detection ? { kind: 'detection', version: 1 } : segmentation ? { kind: 'segmentation', version: 1 } : pose ? { kind: 'pose', version: 1 } : text ? { kind: 'text', version: 1 } : audio ? { kind: 'audio', version: 1 } : image ? { kind: 'image', size: project.model.imageSize, backbone: project.model.backbone } :
    { ...fitTable(project, health.labeled.filter(sample => sample.split === 'train').map(sample => rows.get(sample.id)!)),
      ...tableTransformSettings(project) });
  if (preprocess.kind === 'image' && preprocess.backbone !== extractor?.id) throw new Error('The checkpoint and pretrained backbone do not match.');
  const shape = inputShape(project, preprocess);
  const model = projectModelInfo(project, preprocess);
  if (model.error) throw new Error(model.error);
  const tensorBytes = elements(shape) * 4 * (image ? Math.min(preparedSamples.length, 900) : preparedSamples.length);
  if (model.memory + tensorBytes > memoryLimit) throw new Error('This model and dataset exceed the browser training budget. Reduce image size, batch size or layer width.');

  const samples: Record<Sample['split'], Example[]> = { train: [], val: [], test: [] };
  const useAugment = Boolean(augment && Object.values(augment).some(Boolean));
  // For transfer learning, cache one seeded augmented embedding per training example.
  const random = seeded(project.config.seed);
  let usedBytes = 0;
  const maxCache = 80 * 1024 ** 2;
  for (const [index, sample] of preparedSamples.entries()) {
    if (stopped()) throw new Error('Training stopped during preparation.');
    const row = rows.get(sample.id);
    const item: Example = { sample, row, y: labelVector(project, sample, row, preprocess) };
    if (preprocess.kind === 'pose') {
      if (!encoders.detector) throw new Error('The spatial MobileNet encoder is unavailable.');
      item.y = poseTargets(sample.keypoints ?? [], project.labels);
      item.x = await encoders.detector.encode(await getAsset(sample.hash));
    } else if (preprocess.kind === 'segmentation') {
      if (!encoders.detector) throw new Error('The spatial MobileNet encoder is unavailable.');
      item.mask = rasterize(sample.regions ?? [], project.labels);
      if (sample.regions?.length && !item.mask.some(Boolean)) throw new Error(`“${sample.name}” has regions smaller than the segmentation grid.`);
      item.y = maskTargets(item.mask, project.labels.length + 1);
      item.x = await encoders.detector.encode(await getAsset(sample.hash));
    } else if (preprocess.kind === 'detection') {
      if (!encoders.detector) throw new Error('The spatial MobileNet encoder is unavailable.');
      try { item.y = encodeDetections(detectionTargets(sample.boxes ?? [], project.labels), project.labels.length); }
      catch (error) { throw new Error(`“${sample.name}” could not be encoded. ${(error as Error).message}`); }
      item.x = await encoders.detector.encode(await getAsset(sample.hash));
    } else if (preprocess.kind === 'text') {
      if (!encoders.text) throw new Error('MiniLM is unavailable.');
      item.x = await encoders.text.encode(await (await getAsset(sample.hash)).text());
    } else if (preprocess.kind === 'audio' && usedBytes < maxCache) {
      item.x = logMel(await readClip(await getAsset(sample.hash)));
      usedBytes += item.x.byteLength;
    } else if (preprocess.kind === 'image' && extractor) {
      const pixels = await imageVector(await getAsset(sample.hash), preprocess.size, sample.split === 'train' ? augment : undefined, random);
      item.x = await extractor.encode(pixels);
    } else if (preprocess.kind === 'image' && usedBytes < maxCache && !(sample.split === 'train' && useAugment)) {
      item.x = await imageVector(await getAsset(sample.hash), preprocess.size);
      usedBytes += item.x.byteLength;
    } else if (preprocess.kind === 'table') item.x = tableVector(preprocess, rowValues(project, row!));
    samples[sample.split].push(item);
    if (index % 15 === 0) progress(`${extractor || text || detection || segmentation || pose ? 'Extracting features' : 'Preparing examples'} · ${index + 1} of ${preparedSamples.length}`);
  }
  const code = preprocess.kind === 'table' ? await tableTransformCode(preprocess) : undefined;
  if (code) {
    const { transformFeatures } = await import('../extensions/table-transform');
    const inputs = Object.values(samples).flat();
    progress('Running the custom table transform…');
    const transformed = await transformFeatures(code, inputs.map(item => item.x!), stopped);
    inputs.forEach((item, index) => { item.x = transformed[index]; });
  }
  return { preprocess, shape, samples, useAugment: useAugment && !extractor && !detection && !segmentation && !pose };
}

export async function exampleVector(example: Example, preprocess: Preprocess, aug?: Augment, random?: () => number) {
  if (example.x) return example.x;
  if (preprocess.kind === 'audio') return logMel(await readClip(await getAsset(example.sample.hash)));
  if (preprocess.kind === 'image') return imageVector(example.blob ?? await getAsset(example.sample.hash), preprocess.size, aug, random);
  throw new Error('This row has no prepared input.');
}

export function epochOrder(input: Example[], seed: number, randomize: boolean, balance: boolean) {
  const random = seeded(seed);
  if (!balance || !input[0]?.sample.labels.length) return randomize ? shuffle(input, random) : input.slice();
  const groups = new Map<string, Example[]>();
  for (const item of input) {
    const key = item.sample.labels[0];
    groups.set(key, [...groups.get(key) ?? [], item]);
  }
  const spread = Math.max(...[...groups.values()].map(values => values.length));
  const balanced = [...groups.values()].flatMap(values => Array.from({ length: Math.min(values.length * 4, spread) }, (_, index) => index < values.length ? values[index] : values[Math.floor(random() * values.length)]));
  return randomize ? shuffle(balanced, random) : balanced;
}
