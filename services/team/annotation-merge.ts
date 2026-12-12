import { isDeepStrictEqual } from 'node:util';
import type { ReviewAnnotation } from '../../src/data/dataset-review';

export class AnnotationConflict extends Error {}

function mergeItems<T>(before: T[], draft: T[], current: T[], key: (item: T) => string) {
  const original = new Map(before.map(item => [key(item), item]));
  const proposed = new Map(draft.map(item => [key(item), item]));
  const merged = new Map(current.map(item => [key(item), item]));
  for (const id of new Set([...original.keys(), ...proposed.keys()])) {
    const previous = original.get(id);
    const next = proposed.get(id);
    if (isDeepStrictEqual(previous, next)) continue;
    const stored = merged.get(id);
    if (!isDeepStrictEqual(stored, previous) && !isDeepStrictEqual(stored, next)) {
      throw new AnnotationConflict('Another editor changed the same annotation. Reopen the example to review their edit.');
    }
    if (next) merged.set(id, next);
    else merged.delete(id);
  }
  return [...merged.values()];
}

export function mergeAnnotations(before: ReviewAnnotation | null, draft: ReviewAnnotation, current?: ReviewAnnotation): ReviewAnnotation {
  switch (draft.kind) {
    case 'boxes': return { kind: 'boxes', items: mergeItems(
      before?.kind === 'boxes' ? before.items : [], draft.items, current?.kind === 'boxes' ? current.items : [], item => item.id,
    ) };
    case 'regions': return { kind: 'regions', items: mergeItems(
      before?.kind === 'regions' ? before.items : [], draft.items, current?.kind === 'regions' ? current.items : [], item => item.id,
    ) };
    case 'keypoints': return { kind: 'keypoints', items: mergeItems(
      before?.kind === 'keypoints' ? before.items : [], draft.items, current?.kind === 'keypoints' ? current.items : [], item => item.labelId,
    ) };
  }
}
