import variant from '@jitl/quickjs-wasmfile-release-sync';
import wasmLocation from '@jitl/quickjs-wasmfile-release-sync/wasm?url';
import { newQuickJSWASMModuleFromVariant, newVariant } from 'quickjs-emscripten-core';
import { errorMessage } from '../domain';
import { executeImporter } from './execute';

self.addEventListener('message', async ({ data }: MessageEvent<{ source: string; input: string }>) => {
  try {
    const engine = await newQuickJSWASMModuleFromVariant(newVariant(variant, { wasmLocation }));
    const csv = executeImporter(engine, data.source, data.input);
    self.postMessage({ csv });
  } catch (error) {
    self.postMessage({ error: errorMessage(error) });
  }
}, { once: true });
