import type { ExtensionCommand } from './execute';
export { extensionInputLimit } from './execute';

export function runExtension(source: string, input: string, command: ExtensionCommand) {
  return new Promise<string>((resolve, reject) => {
    const worker = new Worker(new URL('./runner.worker.ts', import.meta.url), { type: 'module' });
    function finish(error?: Error, value?: string) {
      clearTimeout(deadline);
      worker.terminate();
      if (error) reject(error);
      else if (value !== undefined) resolve(value);
      else reject(new Error('The extension returned an invalid result.'));
    }
    const deadline = setTimeout(() => finish(new Error('The extension ran out of time.')), 6000);
    worker.onmessage = ({ data }: MessageEvent<{ output?: string; error?: string }>) => {
      finish(data.error ? new Error(data.error) : undefined, data.output);
    };
    worker.onerror = () => finish(new Error('The extension sandbox could not start.'));
    worker.postMessage({ source, input, command });
  });
}
