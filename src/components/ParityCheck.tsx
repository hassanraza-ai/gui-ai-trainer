import { useEffect, useRef, useState } from 'react';
import { errorMessage, type Run } from '../domain';
import type { WorkerResponse } from '../ml/protocol';
import { askWorker, getRunCheckpoint, newModelWorker } from '../ml/session';

export function ParityCheck({ run }: { run: Run }) {
  const [status, setStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const active = useRef<Worker | null>(null);
  useEffect(() => () => { active.current?.terminate(); active.current = null; }, []);
  function finish(message: string) {
    active.current?.terminate();
    active.current = null;
    setStatus(message);
    setBusy(false);
  }
  async function check() {
    if (active.current) return finish('Check cancelled.');
    setBusy(true);
    setStatus('Comparing predictions…');
    try {
      const worker = newModelWorker();
      active.current = worker;
      const checkpoint = await getRunCheckpoint(run);
      if (active.current !== worker) return;
      worker.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
        if (active.current !== worker) return;
        if (data.type === 'error') finish(data.message);
        if (data.type === 'parity') {
          const r = data.report;
          finish(`${r.passed ? 'Passed' : 'Mismatch'} · ${r.compared} values · largest absolute difference ${r.maxError.toExponential(2)}`);
        }
      };
      worker.onerror = () => finish('Worker unavailable. Check the runtime installation and retry.');
      askWorker(worker, { type: 'parity', run, checkpoint });
    } catch (error) { finish(errorMessage(error)); }
  }
  return <section className="panel padding form-stack">
    <h2>Check ONNX predictions</h2>
    {run.preprocess?.kind === 'table' ? <>
      <small>Compare TensorFlow.js and ONNX Runtime on three synthetic feature vectors. Absolute tolerance 0.0001. This checks the fitted network only, after preprocessing.</small>
      <button className="button small" onClick={() => void check()}>{busy ? 'Cancel comparison' : 'Verify ONNX export'}</button>
      {status && <p role="status">{status}</p>}
    </> : <small>Select a tabular checkpoint to run this comparison.</small>}
  </section>;
}
