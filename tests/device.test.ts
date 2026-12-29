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

import { inspectModel } from '../src/ml/spec';
import { perturb } from '../src/ml/stress';

test('the layer breakdown adds up and ignores disabled layers', () => {
  const info = inspectModel({ name: 'check', imageSize: 28, layers: [
    { type: 'dense', id: 'a', units: 8, activation: 'relu' },
    { type: 'dense', id: 'b', units: 16, activation: 'relu', disabled: true },
  ] }, [4], 3, 2);
  expect(info.params).toBe(67);
  expect(info.steps[0].activationBytes).toBe(64);
  expect(info.steps[1].activationBytes).toBe(0);
  expect(info.steps[0].operations! + info.outputHead.operations).toBe(info.operations);
  expect(info.outputHead.output).toEqual([3]);
});

test('bounded numeric perturbations preserve source rows and non-numeric values', () => {
  const row = { x: '10', y: 'two', z: '' };
  const changed = perturb(row, [{ kind: 'number', name: 'x', mean: 0, scale: 2 },
    { kind: 'category', name: 'y', values: ['two'] }, { kind: 'number', name: 'z', mean: 0, scale: 2 }], 0.5, () => 0.25);
  expect(changed).toEqual({ x: '9.5', y: 'two', z: '' });
  expect(row.x).toBe('10');
  expect(() => perturb(row, [], 2, () => 0)).toThrow();
});
