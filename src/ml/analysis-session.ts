import type { Checkpoint } from '../data/db';
import type { Run } from '../domain';
import type { WorkerRequest, WorkerResponse } from './protocol';
import { askWorker, getRunCheckpoint, newModelWorker } from './session';

type AnalysisRequest = Extract<WorkerRequest, { type: 'boundary' | 'landscape' }>;
type AnalysisResponse = Extract<WorkerResponse, { type: 'boundary' | 'landscape' }>;

export async function analyzeCheckpoint(run: Run, build: (checkpoint: Checkpoint) => AnalysisRequest, signal: AbortSignal) {
  const request = build(await getRunCheckpoint(run));
  signal.throwIfAborted();
  return new Promise<AnalysisResponse>((resolve, reject) => {
    const worker = newModelWorker();
    const cancel = () => { close(); reject(signal.reason); };
    const deadline = setTimeout(() => { close(); reject(new Error('The checkpoint analysis timed out.')); }, 30_000);
    function close() {
      clearTimeout(deadline);
      signal.removeEventListener('abort', cancel);
      worker.terminate();
    }
    signal.addEventListener('abort', cancel, { once: true });
    worker.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
      if (data.type === 'boundary' || data.type === 'landscape') { close(); resolve(data); }
      if (data.type === 'error') { close(); reject(new Error(data.message)); }
    };
    worker.onerror = event => { close(); reject(new Error(event.message || 'The checkpoint analysis worker stopped.')); };
    askWorker(worker, request);
  });
}
