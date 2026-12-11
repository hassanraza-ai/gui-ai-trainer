import { shouldInterruptAfterDeadline, type QuickJSWASMModule } from 'quickjs-emscripten-core';

export const extensionInputLimit = 1024 ** 2;
export type ExtensionCommand = 'importCsv' | 'exportReport' | 'transformFeatures';
const executionError = 'The extension could not process the input or exceeded its execution limits.';

export function executeExtension(engine: QuickJSWASMModule, source: string, input: string, command: ExtensionCommand) {
  if (source.length > 32 * 1024 || new TextEncoder().encode(input).byteLength > extensionInputLimit) {
    throw new Error('The extension or input exceeds the size limit.');
  }

  using runtime = engine.newRuntime();
  runtime.setInterruptHandler(shouldInterruptAfterDeadline(Date.now() + 500));
  runtime.setMemoryLimit(16 * 1024 ** 2);
  runtime.setMaxStackSize(256 * 1024);
  runtime.setModuleLoader(name => name === 'forge:extension' ? source : { error: new Error('Module imports are disabled.') });

  using context = runtime.newContext();
  const transform = command === 'transformFeatures';
  if (transform) {
    const prepared = context.evalCode('delete globalThis.Date; delete Math.random;');
    if (prepared.error) { prepared.error.dispose(); throw new Error(executionError); }
    prepared.value.dispose();
  }
  const adapter = transform ? '(input) => JSON.stringify(handler(JSON.parse(input)))' : 'handler';
  const evaluated = context.evalCode(`import { ${command} as handler } from "forge:extension"; globalThis.__forgeHandler = ${adapter};`,
    'forge:host', { type: 'module' });
  if (evaluated.error) { evaluated.error.dispose(); throw new Error(executionError); }
  evaluated.value.dispose();

  using handler = context.getProp(context.global, '__forgeHandler');
  if (context.typeof(handler) !== 'function') throw new Error(`The extension must export ${command}(input).`);
  using argument = context.newString(input);
  const result = context.callFunction(handler, context.undefined, argument);
  if (result.error) { result.error.dispose(); throw new Error(executionError); }
  using value = result.value;
  if (context.typeof(value) !== 'string') throw new Error('The extension must return text.');
  const output = context.getString(value);
  if (!output.length || new TextEncoder().encode(output).byteLength > extensionInputLimit) throw new Error('The extension must return 1 byte to 1 MB of text.');
  return output;
}
