import { inspectFile } from './inspect-file';

self.addEventListener('message', async (event: MessageEvent<File>) => {
  try { self.postMessage({ report: await inspectFile(event.data) }); }
  catch (error) { self.postMessage({ error: error instanceof Error ? error.message : 'Could not inspect the file.' }); }
});
