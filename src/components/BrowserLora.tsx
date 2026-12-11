import { useEffect, useRef, useState } from 'react';
import { readLoraDataset, splitLoraDataset, type LoraRow } from '../bridge/lora';
import { download } from '../data/download';
import { errorMessage } from '../domain';
import { loadAdapter, saveAdapter } from '../lora-browser/archive';
import {
  maxCompletionTokens, maxRows, type Adapter, type BrowserLoraReport, type BrowserLoraRequest,
  type BrowserLoraResponse, type BrowserSettings,
} from '../lora-browser/protocol';
import { MetricsChart } from './MetricsChart';
import { NumberField } from './ModelBuilder';

const initial = { steps: 48, rank: 4, seed: 42, learningRate: 0.005 } satisfies BrowserSettings;

export default function BrowserLora() {
  const worker = useRef<Worker | null>(null);
  const [settings, setSettings] = useState<BrowserSettings>(initial);
  const [rows, setRows] = useState<LoraRow[]>([]);
  const [adapter, setAdapter] = useState<Adapter>();
  const [report, setReport] = useState<BrowserLoraReport>();
  const [prompt, setPrompt] = useState('');
  const [continuations, setContinuations] = useState<{ baseline: string; adapted: string }>();
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const available = 'gpu' in navigator;
  const split = splitLoraDataset(rows, settings.seed);

  useEffect(() => () => { worker.current?.terminate(); }, []);

  function stop() {
    worker.current?.terminate();
    worker.current = null;
    setProgress('');
  }

  function run(request: BrowserLoraRequest) {
    setError('');
    setContinuations(undefined);
    if (request.type === 'train') { setReport(undefined); setAdapter(undefined); }
    setProgress('Starting…');
    try {
      if (!worker.current) {
        const session = new Worker(new URL('../lora-browser/lora.worker.ts', import.meta.url), { type: 'module' });
        worker.current = session;
        session.onmessage = ({ data }: MessageEvent<BrowserLoraResponse>) => {
          if (worker.current !== session) return;
          if (data.type === 'progress') { setProgress(data.message); return; }
          setProgress('');
          if (data.type === 'trained') { setReport(data.report); setAdapter(data.adapter); }
          if (data.type === 'generated') setContinuations(data);
          if (data.type === 'error') { stop(); setError(data.message); }
        };
        session.onerror = () => { stop(); setError('The WebGPU worker could not start.'); };
      }
      worker.current.postMessage(request);
    } catch (cause) { stop(); setError(errorMessage(cause)); }
  }

  async function open(file: File, kind: 'dataset' | 'adapter') {
    setLoading(true);
    setError('');
    try {
      if (kind === 'dataset') setRows(await readLoraDataset(file));
      else {
        setAdapter(await loadAdapter(file));
        setReport(undefined);
        setContinuations(undefined);
      }
    } catch (cause) { setError(errorMessage(cause)); }
    finally { setLoading(false); }
  }

  const edit = (field: keyof BrowserSettings) => (value: number) => setSettings(previous => ({ ...previous, [field]: value }));
  const base = new URL('.', document.baseURI).href;
  const busy = loading || Boolean(progress);
  return <div className="form-stack">
    <p>Adapt the frozen TinyStories-1M output projection with WebGPU. This small model continues short stories.</p>
    {!available && <p className="muted">WebGPU is unavailable in this browser. Compute Bridge can train on a compatible remote runtime.</p>}
    <label>Browser training dataset (JSONL)<input type="file" accept=".jsonl,application/x-ndjson" disabled={busy} onChange={event => {
      const file = event.currentTarget.files?.[0];
      event.currentTarget.value = '';
      if (file) void open(file, 'dataset');
    }} /></label>
    <small>Use prompt and completion fields. The run samples up to {maxRows.train} training and {maxRows.val} validation examples, with up to {maxCompletionTokens} completion tokens per example.</small>
    {rows.length > 0 && <p role="status">{split.filter(row => row.split === 'train').length} training · {split.filter(row => row.split === 'val').length} validation · {split.filter(row => row.split === 'test').length} held-out</p>}
    <fieldset className="field-grid" disabled={busy} style={{ border: 0, padding: 0, margin: 0 }}>
      <NumberField label="WebGPU steps" value={settings.steps} update={edit('steps')} min={1} max={300} />
      <NumberField label="Adapter rank" value={settings.rank} update={edit('rank')} min={2} max={8} />
      <NumberField label="WebGPU learning rate" value={settings.learningRate} update={edit('learningRate')} min={0.00001} max={0.05} step={0.00001} />
      <NumberField label="WebGPU seed" value={settings.seed} update={edit('seed')} min={0} max={2147483600} />
    </fieldset>
    <div className="row-actions">
      <button className="button primary" disabled={busy || !available || !rows.length} onClick={() => run({
        type: 'train', base, rows: split.filter(row => row.split !== 'test'), settings,
      })}>Train on this device</button>
      {progress && <button className="button" onClick={stop}>Cancel</button>}
      {adapter && <button className="button" disabled={busy} onClick={() => download(saveAdapter(adapter), 'tinystories-adapter.zip')}>Download browser adapter</button>}
    </div>
    {progress && <p role="status">{progress}</p>}
    {report && <section className="help-section flow-stack" aria-label="WebGPU training report">
      <h3>WebGPU training report</h3>
      <dl className="shortcuts">
        <div><dt>Base validation loss</dt><dd>{report.baseline.toFixed(3)}</dd></div>
        <div><dt>Adapter validation loss</dt><dd>{report.validation.toFixed(3)}</dd></div>
        <div><dt>Training / validation tokens</dt><dd>{report.trainTokens} / {report.validationTokens}</dd></div>
      </dl>
      <MetricsChart series={[{ label: 'Training loss', color: '--accent', values: report.losses }]} label="WebGPU training loss by step" />
    </section>}
    <label>Open browser adapter (ZIP)<input type="file" accept=".zip,application/zip" disabled={busy} onChange={event => {
      const file = event.currentTarget.files?.[0];
      event.currentTarget.value = '';
      if (file) void open(file, 'adapter');
    }} /></label>
    {adapter && <section className="help-section flow-stack" aria-label="Preview adapter">
      <label className="field">Story prompt<textarea rows={2} maxLength={1200} placeholder="Once upon a time…" value={prompt} onChange={event => setPrompt(event.target.value)} /></label>
      <div><button className="button" disabled={busy || !prompt.trim() || !available} onClick={() => run({ type: 'generate', base, prompt: prompt.trim(), adapter })}>Compare continuations</button></div>
      {continuations && <dl className="shortcuts" aria-label="Model continuations">
        <div><dt>Base model</dt><dd>{continuations.baseline || 'End of story'}</dd></div>
        <div><dt>With adapter</dt><dd>{continuations.adapted || 'End of story'}</dd></div>
      </dl>}
    </section>}
    {error && <p role="alert" className="negative">{error}</p>}
  </div>;
}
