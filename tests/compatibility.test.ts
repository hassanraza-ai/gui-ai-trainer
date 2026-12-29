import { expect, test } from 'vitest';
import { inspectFile } from '../src/ml/inspect-file';
import { compareOutputs } from '../src/ml/parity';

test('bounded reads check metadata and preserve local-only operation', async () => {
  const json = (value: object) => inspectFile(new File([JSON.stringify(value)], 'model.json'));
  expect((await json({ peft_type: 'LORA' })).format).toBe('PEFT adapter');
  expect((await json({ format: 'your-own-ai.transformer.v4' })).format).toMatch(/Studio/);
  expect((await json({ modelTopology: {}, weightsManifest: [{ paths: ['https://example.invalid/weights'] }] })).details).toContain('1 weight files');
  expect((await json({ class_name: 'Sequential', config: {} })).format).toMatch(/Keras/);
  await expect(json({ other: true })).rejects.toThrow();
  await expect(inspectFile(new File([new Uint8Array(2 ** 21 + 1)], 'model.json'))).rejects.toThrow(/2 MiB/);
  const head = new Uint8Array(24);
  head.set([71,71,85,70,3]);
  expect((await inspectFile(new File([head], 'x.gguf'))).format).toBe('GGUF');
  expect((await inspectFile(new File([new Uint8Array([8,0,0,0,84,70,76,51,0,0,0,0])], 'x.tflite'))).format).toMatch(/LiteRT/);
  await expect(inspectFile(new File(['hello'], 'x.forja'))).rejects.toThrow();
  expect((await inspectFile(new File(['hello'], 'x.pt'))).evidence).toBe('Filename only');
});

test('Safetensors rejects truncated data and unsupported header sizes', async () => {
  const desc = JSON.stringify({ a: { dtype: 'F32', shape: [2], data_offsets: [0, 8] } });
  const header = new ArrayBuffer(8);
  new DataView(header).setBigUint64(0, BigInt(desc.length), true);
  const model = (n: number) => new File([header, desc, new Uint8Array(n)], 'x.safetensors');
  expect((await inspectFile(model(8))).details).toContain('2 stored values');
  await expect(inspectFile(model(7))).rejects.toThrow();
  new DataView(header).setBigUint64(0, 2n ** 60n, true);
  await expect(inspectFile(model(8))).rejects.toThrow();
});

test('prediction checks flag shape changes, non-finite values and excessive drift', () => {
  expect(compareOutputs([1, 2], [1.00001, 2]).passed).toBe(true);
  expect(compareOutputs([1], [1.5]).passed).toBe(false);
  expect(() => compareOutputs([], [1])).toThrow();
  expect(() => compareOutputs([NaN], [1])).toThrow();
});
