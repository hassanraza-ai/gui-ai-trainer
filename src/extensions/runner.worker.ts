import variant from '@jitl/quickjs-wasmfile-release-sync';
import wasmLocation from '@jitl/quickjs-wasmfile-release-sync/wasm?url';
import { newQuickJSWASMModuleFromVariant, newVariant } from 'quickjs-emscripten-core';
import { errorMessage } from '../domain';
import { executeExtension, type ExtensionCommand } from './execute';

self.addEventListener('message', async ({ data }: MessageEvent<{ source: string; input: string; command: ExtensionCommand }>) => {
  try {
    const engine = await newQuickJSWASMModuleFromVariant(newVariant(variant, { wasmLocation }));
    const output = executeExtension(engine, data.source, data.input, data.command);
    self.postMessage({ output });
  } catch (error) {
    self.postMessage({ error: errorMessage(error) });
  }
}, { once: true });
