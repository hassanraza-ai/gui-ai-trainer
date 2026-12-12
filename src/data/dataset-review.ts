import { z } from 'zod';
import { isDetection, isPose, isSegmentation, type Project, type Task } from '../domain';

export const reviewLimit = 500;
const labelIds = z.array(z.string().regex(/^[a-zA-Z0-9_-]{1,128}$/)).max(128).refine(ids => new Set(ids).size === ids.length);
const split = z.enum(['train', 'val', 'test']);
const hash = z.string().regex(/^[a-f0-9]{64}$/);
export const reviewSample = z.strictObject({ hash, name: z.string().min(1).max(180), labels: labelIds, split });
export type ReviewSample = z.infer<typeof reviewSample>;
export type ReviewRecipe = Pick<Project, 'task' | 'labels'>;
export const reviewBatch = z.strictObject({
  samples: z.array(reviewSample).min(1).max(reviewLimit).refine(samples => new Set(samples.map(sample => sample.hash)).size === samples.length),
});
export const reviewPatch = z.union([
  z.strictObject({ hash, key: z.literal('labels'), before: labelIds, value: labelIds }),
  z.strictObject({ hash, key: z.literal('split'), before: split, value: split }),
]);
export type ReviewPatch = z.infer<typeof reviewPatch>;

export function supportsDatasetReview(task: Task) {
  return !isDetection(task) && !isSegmentation(task) && !isPose(task);
}

function labelsIn(target: ReviewRecipe, origin: ReviewRecipe, labels: string[]) {
  return labels.flatMap(id => {
    const label = origin.labels.find(item => item.id === id);
    const corresponding = label && target.labels.find(item => item.name === label.name);
    return corresponding ? [corresponding.id] : [];
  });
}

export function publishReview(project: Project, recipe: ReviewRecipe): ReviewSample[] {
  const distinct = new Map<string, ReviewSample>();
  for (const sample of project.samples) {
    if (sample.excluded || distinct.has(sample.hash)) continue;
    const labels = labelsIn(recipe, project, sample.labels);
    if (labels.length !== sample.labels.length) throw new Error('Share a recipe with the same labels before publishing these examples.');
    distinct.set(sample.hash, {
      hash: sample.hash, name: sample.name.slice(0, 180),
      labels, split: sample.split,
    });
  }
  return [...distinct.values()];
}

export function applyReview(project: Project, recipe: ReviewRecipe, review: ReviewSample[]) {
  const byHash = new Map(review.map(sample => [sample.hash, sample]));
  return {
    ...project,
    samples: project.samples.map(sample => {
      const shared = byHash.get(sample.hash);
      if (!shared || sample.excluded || (project.splitLocked && (sample.split === 'test' || shared.split === 'test'))) return sample;
      const labels = labelsIn(project, recipe, shared.labels);
      if (labels.length !== shared.labels.length) return sample;
      return { ...sample, labels, split: shared.split };
    }),
  };
}
