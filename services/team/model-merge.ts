import { isDeepStrictEqual } from 'node:util';
import type { Layer, ModelSpec } from '../../src/domain';

export class ModelConflict extends Error {}

function mergeValue<T>(base: T, draft: T, current: T, field: string): T {
  if (isDeepStrictEqual(base, draft)) return current;
  if (isDeepStrictEqual(current, base) || isDeepStrictEqual(current, draft)) return draft;
  throw new ModelConflict(`Another editor changed ${field}. Review the saved model before applying those edits again.`);
}

export function mergeModel(base: ModelSpec, draft: ModelSpec, current: ModelSpec): ModelSpec {
  const ids = (model: ModelSpec) => model.layers.map(layer => layer.id);
  const order = mergeValue(ids(base), ids(draft), ids(current), 'the layer order');
  const byId = (model: ModelSpec) => new Map(model.layers.map(layer => [layer.id, layer]));
  const original = byId(base);
  const proposed = byId(draft);
  const latest = byId(current);
  const merged = new Map<string, Layer>();
  for (const id of new Set([...original.keys(), ...proposed.keys(), ...latest.keys()])) {
    const index = original.has(id) ? base.layers.findIndex(layer => layer.id === id) : -1;
    const layer = mergeValue(original.get(id), proposed.get(id), latest.get(id), index < 0 ? 'an added layer' : `layer ${index + 1}`);
    if (layer) merged.set(id, layer);
  }

  return {
    ...current,
    name: mergeValue(base.name, draft.name, current.name, 'the model name'),
    imageSize: mergeValue(base.imageSize, draft.imageSize, current.imageSize, 'the input size'),
    backbone: mergeValue(base.backbone, draft.backbone, current.backbone, 'the pretrained backbone'),
    layers: order.map(id => merged.get(id)!),
  };
}
