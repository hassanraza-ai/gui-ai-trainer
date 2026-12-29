export type Parity = { maxError: number; compared: number; passed: boolean; tolerance: number };
export function compareOutputs(reference: ArrayLike<number>, candidate: ArrayLike<number>): Parity {
  if (!reference.length || reference.length !== candidate.length) throw new Error('The exported output size differs from the checkpoint.');
  let maxError = 0;
  for (let i = 0; i < reference.length; i++) {
    const error = Math.abs(reference[i] - candidate[i]);
    if (!Number.isFinite(error)) throw new Error('A prediction is non-finite. Check the checkpoint before export.');
    maxError = Math.max(maxError, error);
  }
  const tolerance = 1e-4;
  return { compared: reference.length, maxError, tolerance, passed: maxError <= tolerance };
}
