import { z } from 'zod';
import { backboneIds, defaultAugment, defaultConfig, defaultGraph, graphNodes, maxDatasetSnapshots, SCHEMA_VERSION, type Project } from '../domain';

const activation = z.enum(['linear', 'relu', 'sigmoid', 'tanh', 'softmax']);
const key = z.string().min(1).max(128).regex(/^[a-zA-Z0-9_-]+$/);
const hash = z.string().regex(/^[a-f0-9]{64}$/);
const finite = z.number().finite();
const whole = (min: number, max: number) => z.number().int().min(min).max(max);
const decimal = (min: number, max: number) => finite.min(min).max(max);
const task = z.enum(['image-classification', 'image-multilabel', 'tabular-classification', 'tabular-regression', 'audio-classification', 'keyword-spotting', 'text-classification', 'object-detection', 'image-segmentation', 'image-pose']);
const split = z.enum(['train', 'val', 'test']);
const label = z.looseObject({ id: key, name: z.string().min(1).max(180), color: z.string().regex(/^#[0-9a-f]{6}$/i) });
const labels = z.array(label).max(128).refine(values => new Set(values.map(value => value.id)).size === values.length, 'Label IDs must be unique.');
const base = { id: key, disabled: z.boolean().optional() };
const layer = z.discriminatedUnion('type', [
  z.looseObject({ ...base, type: z.literal('dense'), units: whole(1, 1024), activation }),
  z.looseObject({ ...base, type: z.literal('conv'), filters: whole(1, 256), kernel: whole(1, 9), stride: whole(1, 4), activation }),
  z.looseObject({ ...base, type: z.literal('depthwise'), filters: whole(1, 8), kernel: whole(1, 9), stride: whole(1, 4), activation }),
  z.looseObject({ ...base, type: z.literal('maxpool'), size: whole(2, 8) }),
  z.looseObject({ ...base, type: z.literal('avgpool'), size: whole(2, 8) }),
  z.looseObject({ ...base, type: z.literal('dropout'), rate: decimal(0, 0.95) }),
  z.looseObject({ ...base, type: z.literal('activation'), activation }),
  z.looseObject({ ...base, type: z.literal('reshape'), shape: z.array(whole(1, 65_536)).min(1).max(3) }),
  z.looseObject({ ...base, type: z.enum(['gap', 'flatten', 'batchnorm']) }),
]);
export const model = z.looseObject({ name: z.string().max(100), imageSize: whole(16, 224), backbone: z.enum(backboneIds).optional(), layers: z.array(layer).max(32) });
export const config = z.looseObject({
  epochs: whole(1, 200), batchSize: whole(1, 128), learningRate: decimal(0.000001, 1), optimizer: z.enum(['adam', 'sgd', 'rmsprop']),
  schedule: z.enum(['constant', 'cosine', 'step']), loss: z.enum(['default', 'mae']), patience: whole(0, 200), seed: whole(0, 2147483600),
  backend: z.enum(['auto', 'cpu', 'webgl']), shuffle: z.boolean(), balance: z.boolean(), timeBudget: whole(0, 180), pauseHidden: z.boolean(),
});
export const augment = z.looseObject({ flip: z.boolean(), rotate: decimal(0, 45), crop: decimal(0, 0.7), jitter: decimal(0, 0.6), grayscale: z.boolean(), blur: decimal(0, 3) });
const node = z.enum(graphNodes);
const pinnedExtension = z.strictObject({
  id: z.string().min(3).max(80).regex(/^[a-z0-9]+(?:[.-][a-z0-9]+)+$/),
  version: z.string().regex(/^\d{1,4}\.\d{1,4}\.\d{1,4}$/),
});
const codeTransform = z.string().min(1).max(16_384);
export const graph = z.looseObject({
  tableTransform: codeTransform.optional(), tableExtension: pinnedExtension.optional(),
  edges: z.array(z.looseObject({ source: node, target: node })).max(20),
  positions: z.partialRecord(node, z.looseObject({ x: finite, y: finite })),
});
const metrics = z.array(z.looseObject({
  epoch: whole(1, 200), loss: finite, valLoss: finite.nullable(), score: finite.nullable(), valScore: finite.nullable(),
  seconds: finite, learningRate: finite, samplesPerSecond: finite,
})).max(200);
const encoding = z.literal('ordinal').optional();
const column = z.looseObject({ name: z.string().min(1).max(100), kind: z.enum(['number', 'category']), encoding });
const feature = z.discriminatedUnion('kind', [
  z.looseObject({ name: z.string().max(100), kind: z.literal('number'), mean: finite, scale: finite.positive() }),
  z.looseObject({ name: z.string().max(100), kind: z.literal('category'), values: z.array(z.string().max(8192)).max(64), encoding }),
]);
const preprocess = z.discriminatedUnion('kind', [
  z.looseObject({ kind: z.literal('audio'), version: z.literal(1) }),
  z.looseObject({ kind: z.literal('text'), version: z.literal(1) }),
  z.looseObject({ kind: z.literal('segmentation'), version: z.literal(1) }),
  z.looseObject({ kind: z.literal('pose'), version: z.literal(1) }),
  z.looseObject({ kind: z.literal('detection'), version: z.literal(1) }),
  z.looseObject({ kind: z.literal('image'), size: whole(16, 224), backbone: z.enum(backboneIds).optional() }),
  z.looseObject({ kind: z.literal('table'), features: z.array(feature).min(1).max(48), inputSize: whole(1, 1024), customTransform: codeTransform.optional(), transformExtension: pinnedExtension.optional(),
    target: z.looseObject({ mean: finite, scale: finite.positive() }).optional() }),
]);
export const boxAnnotation = z.looseObject({
  id: key, labelId: key, x: decimal(0, 1), y: decimal(0, 1),
  width: decimal(0, 1).positive(), height: decimal(0, 1).positive(),
}).refine(value => value.x + value.width <= 1 + 1e-9 && value.y + value.height <= 1 + 1e-9, 'Boxes must fit inside the image.');
export const landmarkAnnotation = z.object({ labelId: key, x: decimal(0, 1), y: decimal(0, 1) });
export const regionAnnotation = z.object({ id: key, labelId: key,
  points: z.array(z.object({ x: decimal(0, 1), y: decimal(0, 1) })).min(3).max(200),
});
const sample = z.looseObject({
  boxes: z.array(boxAnnotation).max(300).optional(),
  keypoints: z.array(landmarkAnnotation).max(24).optional(),
  regions: z.array(regionAnnotation).max(80).optional(),
  id: key, hash, name: z.string().min(1).max(1000), mime: z.string().max(100), bytes: whole(0, 18 * 1024 ** 2),
  labels: z.array(key).max(128), split, excluded: z.boolean().optional(), addedAt: z.string().datetime(),
  width: whole(1, 36_000_000).optional(), height: whole(1, 36_000_000).optional(),
  fingerprint: z.string().regex(/^[a-f0-9]{16}$/).optional(), group: z.string().max(1000).optional(),
});
const detectionTarget = z.looseObject({ label: whole(0, 127), x: decimal(0, 1), y: decimal(0, 1), width: decimal(0, 1), height: decimal(0, 1) });
const run = z.looseObject({
  id: key, name: z.string().max(100), notes: z.string().max(1000), createdAt: z.string().datetime(),
  status: z.enum(['running', 'paused', 'completed', 'stopped', 'failed']), config, model, task, labels, augment,
  datasetHash: hash, preprocess: preprocess.optional(), metrics, evaluatedOn: split.optional(),
  predictions: z.array(z.looseObject({ sampleId: key, name: z.string().max(1000), actual: z.array(finite).max(128), values: z.array(finite).max(128), group: z.string().optional(),
    mask: z.array(whole(0, 128)).max(784).optional(), actualMask: z.array(whole(0, 128)).max(784).optional(),
    objects: z.array(detectionTarget.extend({ score: decimal(0, 1) })).max(100).optional(), truth: z.array(detectionTarget).max(300).optional(),
  })).max(3000).optional(),
  holdoutUses: whole(0, 1_000_000).optional(), backend: z.string().max(40).optional(),
  checkpoint: whole(1, 200).optional(), bestEpoch: whole(1, 200).optional(), error: z.string().max(20000).optional(),
  trial: z.looseObject({ id: key, index: whole(1, 20), total: whole(8, 20), width: decimal(0.5, 2), dropout: decimal(0, 0.95).nullable(), augmentation: decimal(0, 2).nullable() }).optional(),
  forkedFrom: z.object({ runId: key, name: z.string().max(100), epoch: whole(1, 200) }).optional(),
});
const test = z.looseObject({
  id: key, name: z.string().max(1000), hash: hash.optional(), mime: z.string().max(100).optional(),
  row: z.array(z.string().max(8192)).max(49).optional(), expected: z.string().max(500),
});
const snapshot = z.object({
  version: whole(1, Number.MAX_SAFE_INTEGER), createdAt: z.string().datetime(), hash, definitionHash: hash,
  samples: z.array(z.object({ id: key, hash, annotationHash: hash, split, excluded: z.boolean() })).max(10_000)
    .refine(items => new Set(items.map(item => item.id)).size === items.length, 'Snapshot example IDs must be unique.'),
});
const schema = z.looseObject({
  schemaVersion: z.literal(SCHEMA_VERSION), id: key, name: z.string().min(1).max(80), description: z.string().max(500),
  createdAt: z.string().datetime(), updatedAt: z.string().datetime(), task, labels,
  samples: z.array(sample).max(10_000), columns: z.array(column).max(49), target: z.string().max(100),
  datasetSnapshots: z.array(snapshot).max(maxDatasetSnapshots)
    .refine(items => items.every((item, index) => !index || item.version > items[index - 1].version), 'Snapshot versions must increase.').optional(),
  model, config, augment, graph, runs: z.array(run).max(200), tests: z.array(test).max(2000),
  assignment: z.object({ code: z.string().regex(/^1~[a-z]+~[0-9]{1,10}$/), seed: whole(0, 2147483600), datasetHash: hash }).optional(),
  archived: z.boolean().optional(), splitLocked: z.boolean(), guided: z.boolean().optional(), shipped: z.boolean().optional(),
});
const defaults = z.looseObject({ name: z.string().min(1).max(80), task, model, config, augment, graph, labels });

export function parseProject(raw: unknown): Project {
  const input = z.looseObject({ schemaVersion: z.string() }).parse(raw);
  if (input.schemaVersion !== SCHEMA_VERSION) throw new Error(`Project schema ${input.schemaVersion} is unsupported in this version of Forge.`);
  const parsed = schema.safeParse(raw);
  if (!parsed.success) throw new Error(`This project has invalid data at ${parsed.error.issues[0]?.path.join('.') || 'its manifest'}.`);
  const project = parsed.data;
  const unique = (items: { id: string }[]) => new Set(items.map(item => item.id)).size === items.length;
  if (!unique(project.runs) || !unique(project.samples) || !unique(project.tests) || !unique(project.model.layers)) throw new Error('The project contains conflicting IDs.');
  const labelIds = new Set(project.labels.map(label => label.id));
  if (project.samples.some(item => item.boxes && (!unique(item.boxes) || item.boxes.some(value => !labelIds.has(value.labelId))))) {
    throw new Error('An image contains conflicting box IDs or references a missing class.');
  }
  if (project.samples.some(item => item.regions && (!unique(item.regions) || item.regions.some(value => !labelIds.has(value.labelId))))) {
    throw new Error('An image contains conflicting mask region IDs or references a missing class.');
  }
  if (project.samples.some(item => item.keypoints && (new Set(item.keypoints.map(point => point.labelId)).size !== item.keypoints.length
    || item.keypoints.some(point => !labelIds.has(point.labelId))))) {
    throw new Error('An image contains duplicate or unknown pose landmarks.');
  }
  return project;
}

const checkpointSchema = z.looseObject({
  epoch: whole(1, 200), runId: key, topology: z.looseObject({ class_name: z.enum(['Model', 'Sequential', 'Functional']), config: z.unknown() }),
  specs: z.array(z.looseObject({ name: z.string().max(255), shape: z.array(whole(0, 2_000_000)).max(4), dtype: z.enum(['float32', 'int32', 'bool']), group: z.enum(['model', 'optimizer']).optional() })).max(500),
  trainingConfig: z.unknown().optional(),
  progress: z.looseObject({ metrics, preprocess, bestEpoch: whole(1, 200), backend: z.string().max(40) }).optional(),
});

export function parseCheckpoint(raw: unknown) {
  const parsed = checkpointSchema.safeParse(raw);
  if (!parsed.success) throw new Error(`A checkpoint has invalid ${parsed.error.issues[0]?.path.join('.') || 'metadata'}.`);
  return parsed.data;
}

export function parseRecipe(value: unknown) {
  const raw = z.looseObject({ version: z.literal(1) }).parse(value);
  const parsed = defaults.safeParse({
    ...raw, config: { ...defaultConfig, ...raw.config as object }, augment: { ...defaultAugment, ...raw.augment as object }, graph: raw.graph ?? defaultGraph,
  });
  if (!parsed.success) throw new Error('The recipe link has an invalid project configuration.');
  return parsed.data;
}
