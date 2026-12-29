import { useEffect, useRef, useState } from 'react';
import { Modal } from '../App';
import { formatBytes } from '../domain';
import type { Inspection } from '../ml/inspect-file';

export default function FileInspector({ close }: { close: () => void }) {
  const worker = useRef<Worker | null>(null);
  const [report, setReport] = useState<Inspection>();
  const [size, setSize] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => () => worker.current?.terminate(), []);
  function finish(message = '') {
    worker.current?.terminate();
    worker.current = null;
    setBusy(false);
    setError(message);
  }
  function read(file: File) {
    finish();
    setReport(undefined);
    setSize(file.size);
    try {
      const w = new Worker(new URL('../ml/inspect.worker.ts', import.meta.url), { type: 'module' });
      worker.current = w;
      setBusy(true);
      w.onmessage = ({ data }: MessageEvent<{ report?: Inspection; error?: string }>) => {
        if (worker.current !== w) return;
        setReport(data.report);
        finish(data.error);
      };
      w.onerror = () => { if (worker.current === w) finish('Inspection failed. Try a smaller file.'); };
      w.postMessage(file);
    } catch { finish('File inspection is unavailable in this browser.'); }
  }
  return <Modal title="Model compatibility" close={close}><div className="form-stack">
    <p>Read local metadata without running the model or uploading the file. A recognized format can still have incompatible layers or missing weights.</p>
    <label>Model or configuration file<input type="file" onChange={event => {
      const file = event.target.files?.[0];
      event.target.value = '';
      if (file) read(file);
    }} /></label>
    <small>ONNX up to 8 MiB · JSON or Safetensors index up to 2 MiB · GGUF and TFLite headers · archive and framework hints</small>
    {busy && <button className="button" onClick={() => finish()}>Cancel inspection</button>}
    {error && <p role="alert" className="negative">{error}</p>}
    {report && <div role="status" className="notice" style={{ overflowWrap: 'anywhere' }}>
      <h3>{report.format}</h3><small>{report.evidence} · {formatBytes(size)}</small>
      <ul>{report.details.map((detail, i) => <li key={i}>{detail}</li>)}</ul><p>{report.next}</p>
    </div>}
  </div></Modal>;
}
