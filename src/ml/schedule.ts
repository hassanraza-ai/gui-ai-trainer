import type { Run } from '../domain';

export function learningRate(run: Run, epoch: number) {
  const { schedule, learningRate: base, epochs } = run.config;
  const progress = (epoch - 1) / Math.max(1, epochs - 1);
  if (schedule === 'cosine') return base * (0.1 + 0.9 * (1 + Math.cos(Math.PI * progress)) / 2);
  if (schedule === 'step') return base * 0.5 ** Math.floor(progress * 3);
  return base;
}
