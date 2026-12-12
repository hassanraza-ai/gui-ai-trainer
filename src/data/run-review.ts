import { z } from 'zod';
import type { Run } from '../domain';

export const reviewId = z.string().uuid();
export const runReview = z.strictObject({
  name: z.string().trim().min(1).max(100), model: z.string().trim().min(1).max(100),
  epoch: z.number().int().min(1).max(200), created: z.iso.datetime(),
  metric: z.strictObject({ loss: z.number(), valLoss: z.number().nullable(), score: z.number().nullable(), valScore: z.number().nullable() }).nullable(),
});
export type RunReview = z.infer<typeof runReview> & { id: string };
export type RunComment = { id: string; author: string; text: string; created: string; canDelete: boolean };
export const commentText = z.string().trim().min(1).max(2000);

export function summarizeRun(run: Run) {
  const epoch = run.bestEpoch ?? run.checkpoint;
  if (!epoch) throw new Error('Train a checkpoint before sharing a run.');
  const metric = run.metrics.find(point => point.epoch === epoch);
  return runReview.parse({
    name: run.name.trim() || 'Training run', model: run.model.name.trim() || 'Model', epoch, created: run.createdAt,
    metric: metric ? { loss: metric.loss, valLoss: metric.valLoss, score: metric.score, valScore: metric.valScore } : null,
  });
}
