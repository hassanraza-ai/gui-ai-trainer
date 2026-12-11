import { expect, test } from 'vitest';
import variant from '@jitl/quickjs-wasmfile-release-sync';
import { newQuickJSWASMModuleFromVariant } from 'quickjs-emscripten-core';
import { executeImporter } from '../src/extensions/execute';
import { parseExtension } from '../src/data/extension-manifest';

test('importer modules receive plain text and have bounded execution and no host APIs', async () => {
  const engine = await newQuickJSWASMModuleFromVariant(variant);
  expect(executeImporter(engine, `
    export const importCsv = input => [typeof fetch, typeof document, typeof indexedDB, input].join(',');
  `, 'visible')).toBe('undefined,undefined,undefined,visible');
  expect(() => executeImporter(engine, `
    import "https://example.invalid/module.mjs";
    export const importCsv = input => input;
  `, 'private')).toThrow(/execution limits/);
  expect(() => executeImporter(engine, `
    export function importCsv() { while (true) {} }
  `, '')).toThrow(/execution limits/);
  expect(() => executeImporter(engine, `
    export function importCsv() { return new ArrayBuffer(20 * 1024 ** 2); }
  `, '')).toThrow(/execution limits/);
  expect(() => executeImporter(engine, `
    export const importCsv = () => 'x'.repeat(1024 ** 2 + 1);
  `, '')).toThrow(/1 MB/);
});

test('an unsigned manifest cannot install an executable importer', () => {
  const manifest = {
    apiVersion: 1, id: 'lab.importer', name: 'Lab importer', author: 'Lab', version: '1.0.0', description: 'Convert a table',
    templates: [], importer: { name: 'Lab importer', extensions: ['.lab'], permission: 'register:importer', module: 'export const importCsv = value => value;' },
  };
  expect(() => parseExtension(manifest)).toThrow(/trusted signed/);
  expect(parseExtension(manifest, true).importer?.name).toBe('Lab importer');
});
