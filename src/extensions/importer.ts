export { extensionInputLimit } from './execute';

export function runImporter(source: string, input: string) {
  return new Promise<string>((resolve, reject) => {
    const worker = new Worker(new URL('./importer.worker.ts', import.meta.url), { type: 'module' });
    function finish(error?: Error, value?: string) {
      clearTimeout(deadline);
      worker.terminate();
      if (error) reject(error);
      else if (value !== undefined) resolve(value);
      else reject(new Error('The extension returned an invalid result.'));
    }
    const deadline = setTimeout(() => finish(new Error('The extension ran out of time.')), 6000);
    worker.onmessage = ({ data }: MessageEvent<{ csv?: string; error?: string }>) => {
      finish(data.error ? new Error(data.error) : undefined, data.csv);
    };
    worker.onerror = () => finish(new Error('The extension sandbox could not start.'));
    worker.postMessage({ source, input });
  });
}
