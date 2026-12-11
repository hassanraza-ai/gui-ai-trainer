import { openSandbox } from './browser-engine';
import { errorMessage } from '../domain';
import { executeExtension, type ExtensionCommand } from './execute';

self.addEventListener('message', async ({ data }: MessageEvent<{ source: string; input: string; command: ExtensionCommand }>) => {
  try {
    const engine = await openSandbox();
    const output = executeExtension(engine, data.source, data.input, data.command);
    self.postMessage({ output });
  } catch (error) {
    self.postMessage({ error: errorMessage(error) });
  }
}, { once: true });
