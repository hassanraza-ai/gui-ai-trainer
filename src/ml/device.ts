import type { TrainConfig } from '../domain';

export type Profile = 'Ultra Lite' | 'Lite';
export type Device = { threads?: number; memoryGiB?: number; mobile: boolean; webgpu: boolean };
export type TensorStats = { bytes: number; count: number; estimated: boolean };
export type Benchmark = { elapsedMs: number; operations: number; checksum: number; megaOps: number };

export function recommend(device: Device, modelBytes: number): Profile | 'Balanced' {
  if (device.mobile || (device.memoryGiB ?? Infinity) <= 2 || (device.threads ?? Infinity) <= 2) return 'Ultra Lite';
  if (!device.threads || !device.memoryGiB || device.threads <= 4 || device.memoryGiB <= 4 ||
      modelBytes > device.memoryGiB * 1024 ** 3 / 16) return 'Lite';
  return 'Balanced';
}

export function profileSettings(config: TrainConfig, profile: Profile): TrainConfig {
  const tiny = profile === 'Ultra Lite';
  return { ...config, backend: 'cpu', batchSize: Math.min(config.batchSize, tiny ? 1 : 4),
    epochs: Math.min(config.epochs, tiny ? 3 : 6), pauseHidden: true };
}

// A fixed single-threaded arithmetic probe. Keep the rendered result observable.
export function probe(): Benchmark {
  const side = 64, repeats = 32;
  const a = Float32Array.from({ length: side * side }, (_, i) => ((i * 17) % 113) / 113);
  const b = Float32Array.from(a, x => 1 - x);
  const start = performance.now();
  let checksum = 0;
  for (let pass = 0; pass < repeats; pass++) {
    for (let row = 0; row < side; row++) for (let col = 0; col < side; col++) {
      let sum = 0;
      for (let k = 0; k < side; k++) sum += a[row * side + k] * b[k * side + col];
      checksum += sum;
    }
  }
  const elapsedMs = Math.max(0.01, performance.now() - start);
  const operations = repeats * side ** 3 * 2;
  return { elapsedMs, operations, checksum, megaOps: operations / elapsedMs / 1000 };
}
