import { expect, test } from 'vitest';
import variant from '@jitl/quickjs-wasmfile-release-sync';
import { newQuickJSWASMModuleFromVariant } from 'quickjs-emscripten-core';
import { executeExtension } from '../src/extensions/execute';
import { parseExtension } from '../src/data/extension-manifest';

test('importer modules receive plain text and have bounded execution and no host APIs', async () => {
  const engine = await newQuickJSWASMModuleFromVariant(variant);
  expect(executeExtension(engine, `
    export const importCsv = input => [typeof fetch, typeof document, typeof indexedDB, input].join(',');
  `, 'visible', 'importCsv')).toBe('undefined,undefined,undefined,visible');
  expect(() => executeExtension(engine, `
    import "https://example.invalid/module.mjs";
    export const importCsv = input => input;
  `, 'private', 'importCsv')).toThrow(/execution limits/);
  expect(() => executeExtension(engine, `
    export function importCsv() { while (true) {} }
  `, '', 'importCsv')).toThrow(/execution limits/);
  expect(() => executeExtension(engine, `
    export function importCsv() { return new ArrayBuffer(20 * 1024 ** 2); }
  `, '', 'importCsv')).toThrow(/execution limits/);
  expect(() => executeExtension(engine, `
    export const importCsv = () => 'x'.repeat(1024 ** 2 + 1);
  `, '', 'importCsv')).toThrow(/1 MB/);
});

test('an unsigned manifest cannot install an executable importer', () => {
  const manifest = {
    apiVersion: 1, id: 'lab.importer', name: 'Lab importer', author: 'Lab', version: '1.0.0', description: 'Convert a table',
    templates: [], importer: { name: 'Lab importer', extensions: ['.lab'], permission: 'register:importer', module: 'export const importCsv = value => value;' },
  };
  expect(() => parseExtension(manifest)).toThrow(/trusted signed/);
  expect(parseExtension(manifest, true).importer?.name).toBe('Lab importer');
});

test('exporters convert report data through their declared entry point', async () => {
  const engine = await newQuickJSWASMModuleFromVariant(variant);
  expect(executeExtension(engine, `
    export const exportReport = input => 'epoch,' + JSON.parse(input).metrics[0].epoch;
  `, '{"metrics":[{"epoch":5}]}', 'exportReport')).toBe('epoch,5');
});

test('a custom code node receives arrays and returns numeric arrays', async () => {
  const engine = await newQuickJSWASMModuleFromVariant(variant);
  expect(executeExtension(engine, `
    export function transformFeatures(rows) {
      if (typeof Date !== 'undefined' || typeof Math.random !== 'undefined') throw new Error('Non-determinism is disabled');
      return rows.map(row => row.map(value => value * 2));
    }
  `, '[[1,2],[-4,3]]', 'transformFeatures')).toBe('[[2,4],[-8,6]]');
});

test('a node release must be signed and compatible with this Forge version', () => {
  const release = {
    apiVersion: 1, id: 'lab.clip', name: 'Clip features', author: 'Lab', version: '1.0.0', description: 'Limit encoded values',
    templates: [], forge: '>=3.0 <3.1',
    node: { name: 'Clip values', permission: 'register:node', module: 'export const transformFeatures = rows => rows;' },
  };
  expect(() => parseExtension(release)).toThrow(/trusted signed/);
  expect(parseExtension(release, true).node?.name).toBe('Clip values');
  expect(() => parseExtension({ ...release, forge: '>=2.0 <2.1' }, true)).toThrow(/requires Forge/);
  expect(() => parseExtension({ ...release, forge: '>=0.1 <0.2' }, true)).toThrow(/requires Forge/);
  expect(() => parseExtension({ ...release, forge: '>=2.1 <3.0' }, true)).toThrow(/requires Forge/);
  expect(() => parseExtension({ ...release, forge: '>=1.0 <2.0' }, true)).toThrow(/requires Forge/);
});
