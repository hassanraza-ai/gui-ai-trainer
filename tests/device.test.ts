import { expect, test } from 'vitest';
import { defaultConfig } from '../src/domain';
import { probe, profileSettings, recommend } from '../src/ml/device';

test('profiles tolerate unknown hardware and never increase work', () => {
  const missing = { mobile: false, webgpu: false };
  expect(recommend(missing, 0)).toBe('Lite');
  expect(recommend({ ...missing, threads: 2 }, 0)).toBe('Ultra Lite');
  expect(recommend({ ...missing, mobile: true }, 0)).toBe('Ultra Lite');
  expect(recommend({ ...missing, threads: 8, memoryGiB: 8 }, 0)).toBe('Balanced');
  expect(recommend({ ...missing, threads: 8, memoryGiB: 8 }, 1024 ** 3)).toBe('Lite');
  expect(profileSettings(defaultConfig, 'Ultra Lite')).toMatchObject({ batchSize: 1, epochs: 3, backend: 'cpu', pauseHidden: true, seed: defaultConfig.seed });
  expect(profileSettings({ ...defaultConfig, epochs: 2, batchSize: 1 }, 'Lite')).toMatchObject({ epochs: 2, batchSize: 1 });
  expect(probe().checksum).toEqual(probe().checksum);
});
