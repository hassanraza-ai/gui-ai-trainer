import variant from '@jitl/quickjs-wasmfile-release-sync';
import wasmLocation from '@jitl/quickjs-wasmfile-release-sync/wasm?url';
import { memoizePromiseFactory, newQuickJSWASMModuleFromVariant, newVariant } from 'quickjs-emscripten-core';

export const openSandbox = memoizePromiseFactory(() => newQuickJSWASMModuleFromVariant(newVariant(variant, { wasmLocation })));
