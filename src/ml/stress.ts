import type { Feature } from '../domain';

// Perturb by a fraction of the training scale, independently for each row.
export function perturb(row: Record<string, string>, features: Feature[], amount: number, random: () => number) {
  if (![0.05, 0.1, 0.25, 0.5].includes(amount)) throw new Error('Select a supported noise level.');
  const copy = { ...row };
  for (const feature of features) {
    if (feature.kind !== 'number') continue;
    const raw = row[feature.name];
    if (!raw?.trim() || !Number.isFinite(Number(raw))) continue;
    copy[feature.name] = String(Number(raw) + (random() * 2 - 1) * amount * feature.scale);
  }
  return copy;
}
