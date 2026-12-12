import { z } from 'zod';
import { isDetection, isPose, isSegmentation, type Project, type Sample, type Task } from '../domain';
import { boxAnnotation, landmarkAnnotation, regionAnnotation } from './schema';

export const reviewLimit = 500;
export const reviewBytes = 2 * 1024 ** 2;
const labelIds = z.array(z.string().regex(/^[a-zA-Z0-9_-]{1,128}$/)).max(128).refine(ids => new Set(ids).size === ids.length);
const split = z.enum(['train', 'val', 'test']);
const hash = z.string().regex(/^[a-f0-9]{64}$/);
const unique = (values: string[]) => new Set(values).size === values.length;

export const reviewAnnotation = z.discriminatedUnion('kind', [
  z.strictObject({ kind: z.literal('boxes'), items: z.array(boxAnnotation.strip()).max(300).refine(items => unique(items.map(item => item.id))) }),
  z.strictObject({ kind: z.literal('regions'), items: z.array(regionAnnotation).max(80).refine(items => unique(items.map(item => item.id))) }),
  z.strictObject({ kind: z.literal('keypoints'), items: z.array(landmarkAnnotation).max(24).refine(items => unique(items.map(item => item.labelId))) }),
]);
export type ReviewAnnotation = z.infer<typeof reviewAnnotation>;
export const reviewSample = z.strictObject({
  hash, name: z.string().min(1).max(180), labels: labelIds, split, annotation: reviewAnnotation.optional(),
});
export type ReviewSample = z.infer<typeof reviewSample>;
export type ReviewRecipe = Pick<Project, 'task' | 'labels'>;
export const reviewBatch = z.strictObject({
  samples: z.array(reviewSample).min(1).max(reviewLimit).refine(samples => unique(samples.map(sample => sample.hash))),
});
export const reviewPatch = z.discriminatedUnion('key', [
  z.strictObject({ hash, key: z.literal('labels'), before: labelIds, value: labelIds }),
  z.strictObject({ hash, key: z.literal('split'), before: split, value: split }),
  z.strictObject({ hash, key: z.literal('annotation'), before: reviewAnnotation.nullable(), value: reviewAnnotation }),
]);
export type ReviewPatch = z.infer<typeof reviewPatch>;

export function annotationKind(task: Task): ReviewAnnotation['kind'] | undefined {
  if (isDetection(task)) return 'boxes';
  if (isSegmentation(task)) return 'regions';
  if (isPose(task)) return 'keypoints';
}

function labelIn(target: ReviewRecipe, origin: ReviewRecipe, id: string) {
  const label = origin.labels.find(item => item.id === id);
  return label && target.labels.find(item => item.name === label.name)?.id;
}

function labelsIn(target: ReviewRecipe, origin: ReviewRecipe, labels: string[]) {
  return labels.flatMap(id => {
    const mapped = labelIn(target, origin, id);
    return mapped ? [mapped] : [];
  });
}

function translate(annotations: ReviewAnnotation, target: ReviewRecipe, origin: ReviewRecipe): ReviewAnnotation | undefined {
  const map = <T extends { labelId: string }>(items: T[]) => items.flatMap(item => {
    const labelId = labelIn(target, origin, item.labelId);
    return labelId ? [{ ...item, labelId }] : [];
  });
  switch (annotations.kind) {
    case 'boxes': {
      const items = map(annotations.items);
      if (items.length === annotations.items.length) return { kind: 'boxes', items };
      break;
    }
    case 'regions': {
      const items = map(annotations.items);
      if (items.length === annotations.items.length) return { kind: 'regions', items };
      break;
    }
    case 'keypoints': {
      const items = map(annotations.items);
      if (items.length === annotations.items.length) return { kind: 'keypoints', items };
      break;
    }
  }
}

function localAnnotation(sample: Sample, kind: ReviewAnnotation['kind'] | undefined): ReviewAnnotation | undefined {
  if (kind === 'boxes' && sample.boxes) return { kind, items: sample.boxes };
  if (kind === 'regions' && sample.regions) return { kind, items: sample.regions };
  if (kind === 'keypoints' && sample.keypoints) return { kind, items: sample.keypoints };
}

export function applyAnnotation(sample: Sample, annotation: ReviewAnnotation): Sample {
  const labels = [...new Set(annotation.items.map(item => item.labelId))];
  switch (annotation.kind) {
    case 'boxes': return { ...sample, labels, boxes: annotation.items };
    case 'regions': return { ...sample, labels, regions: annotation.items };
    case 'keypoints': return { ...sample, labels, keypoints: annotation.items };
  }
}

export function publishReview(project: Project, recipe: ReviewRecipe): ReviewSample[] {
  if (project.task !== recipe.task) throw new Error('Choose a project with the same task as this recipe.');
  const kind = annotationKind(recipe.task);
  const distinct = new Map<string, ReviewSample>();
  for (const sample of project.samples) {
    if (sample.excluded || distinct.has(sample.hash)) continue;
    const source = localAnnotation(sample, kind);
    const annotation = source ? translate(source, recipe, project) : undefined;
    const labels = kind ? [] : labelsIn(recipe, project, sample.labels);
    if ((source && !annotation) || (!kind && labels.length !== sample.labels.length)) {
      throw new Error('Share a recipe with the same labels before publishing these examples.');
    }
    distinct.set(sample.hash, { hash: sample.hash, name: sample.name.slice(0, 180), labels, split: sample.split, annotation });
  }
  return [...distinct.values()];
}

export function applyReview(project: Project, recipe: ReviewRecipe, review: ReviewSample[]) {
  if (project.task !== recipe.task) return project;
  const kind = annotationKind(recipe.task);
  const byHash = new Map(review.map(sample => [sample.hash, sample]));
  return {
    ...project,
    samples: project.samples.map(sample => {
      const shared = byHash.get(sample.hash);
      if (!shared || sample.excluded || (project.splitLocked && (sample.split === 'test' || shared.split === 'test'))) return sample;
      if (kind) {
        if (!shared.annotation) return { ...sample, split: shared.split };
        if (shared.annotation.kind !== kind) return sample;
        const annotation = translate(shared.annotation, project, recipe);
        return annotation ? applyAnnotation({ ...sample, split: shared.split }, annotation) : sample;
      }
      const labels = labelsIn(project, recipe, shared.labels);
      if (labels.length !== shared.labels.length) return sample;
      return { ...sample, labels, split: shared.split };
    }),
  };
}
