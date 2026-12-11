import { shouldInterruptAfterDeadline, type QuickJSWASMModule } from 'quickjs-emscripten-core';

export const extensionInputLimit = 1024 ** 2;
const executionError = 'The importer could not read this file or exceeded its execution limits.';

export function executeImporter(engine: QuickJSWASMModule, source: string, input: string) {
  if (source.length > 32 * 1024 || new TextEncoder().encode(input).byteLength > extensionInputLimit) {
    throw new Error('The extension or input exceeds the import limit.');
  }

  using runtime = engine.newRuntime();
  runtime.setInterruptHandler(shouldInterruptAfterDeadline(Date.now() + 500));
  runtime.setMemoryLimit(16 * 1024 ** 2);
  runtime.setMaxStackSize(256 * 1024);
  runtime.setModuleLoader(name => name === 'forge:importer' ? source : { error: new Error('Module imports are disabled.') });

  using context = runtime.newContext();
  const evaluated = context.evalCode('import { importCsv } from "forge:importer"; globalThis.__forgeImportCsv = importCsv;',
    'forge:host', { type: 'module' });
  if (evaluated.error) { evaluated.error.dispose(); throw new Error(executionError); }
  evaluated.value.dispose();

  using importer = context.getProp(context.global, '__forgeImportCsv');
  if (context.typeof(importer) !== 'function') throw new Error('The extension must export importCsv(input).');
  using argument = context.newString(input);
  const result = context.callFunction(importer, context.undefined, argument);
  if (result.error) { result.error.dispose(); throw new Error(executionError); }
  using value = result.value;
  if (context.typeof(value) !== 'string') throw new Error('The importer must return CSV text.');
  const csv = context.getString(value);
  if (!csv.length || new TextEncoder().encode(csv).byteLength > extensionInputLimit) throw new Error('The importer must return 1 byte to 1 MB of CSV.');
  return csv;
}
