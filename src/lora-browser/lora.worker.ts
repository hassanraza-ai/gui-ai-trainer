import { errorMessage } from '../domain';
import { openLanguageModel, type BrowserLanguageModel } from './model';
import type { BrowserLoraRequest, BrowserLoraResponse } from './protocol';
import { generate, startGpu, trainAdapter } from './train';

let model: BrowserLanguageModel | undefined;
let busy = false;
const send = (response: BrowserLoraResponse) => self.postMessage(response);
const progress = (message: string) => send({ type: 'progress', message });

self.addEventListener('message', async ({ data }: MessageEvent<BrowserLoraRequest>) => {
  if (busy) return;
  busy = true;
  try {
    if (!model) {
      progress('Starting WebGPU and loading TinyStories…');
      await startGpu();
      model = await openLanguageModel(data.base);
    }
    if (data.type === 'train') {
      const { adapter, report } = await trainAdapter(model, data.rows, data.settings, progress);
      self.postMessage({ type: 'trained', adapter, report } satisfies BrowserLoraResponse, { transfer: [adapter.a.buffer, adapter.b.buffer] });
    } else {
      send({ type: 'generated', ...await generate(model, data.prompt, data.adapter, progress) });
    }
  } catch (error) { send({ type: 'error', message: errorMessage(error) }); }
  finally { busy = false; }
});
