import { lazy, Suspense, useMemo, useState } from 'react';
import { ArrowDownToLine } from 'lucide-react';
import { Modal } from '../App';
import { ggufNotebook, loraJob, loraNotebook, readLoraDataset, readLoraReport, splitLoraDataset, type LoraMetrics, type LoraRow, type LoraSettings } from '../bridge/lora';
import { download } from '../data/download';
import { errorMessage } from '../domain';
import { MetricsChart } from './MetricsChart';
import { NumberField } from './ModelBuilder';

const BrowserLora = lazy(() => import('./BrowserLora'));

const initial: LoraSettings = { steps: 100, rank: 8, maxTokens: 384, seed: 42, learningRate: 0.0002 };

export function LoraLab({ close }: { close: () => void }) {
  const [local, setLocal] = useState(false);
  const [config, setConfig] = useState(initial);
  const [rows, setRows] = useState<LoraRow[]>([]);
  const [report, setReport] = useState<LoraMetrics>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const split = useMemo(() => splitLoraDataset(rows, config.seed), [rows, config.seed]);

  function edit(key: keyof LoraSettings) {
    return (value: number) => setConfig(previous => ({ ...previous, [key]: value }));
  }

  async function run(task: () => Promise<void>) {
    setBusy(true);
    setError('');
    try { await task(); }
    catch (cause) { setError(errorMessage(cause)); }
    finally { setBusy(false); }
  }

  return <Modal title="LoRA fine-tuning" close={close}>
    <div className="row-actions" role="group" aria-label="Training runtime">
      <button className="button" aria-pressed={!local} onClick={() => setLocal(false)}>Compute Bridge</button>
      <button className="button" aria-pressed={local} disabled={busy} onClick={() => setLocal(true)}>Browser WebGPU</button>
    </div>
    <div className="top-gap">
    {local ? <Suspense fallback={<p role="status">Opening WebGPU training…</p>}><BrowserLora /></Suspense> : <div className="form-stack">
      <p>Train a SmolLM2 135M adapter from prompt and completion examples using Compute Bridge.</p>
      <label>Training dataset (JSONL)<input type="file" accept=".jsonl,application/x-ndjson" disabled={busy} onChange={event => {
        const file = event.currentTarget.files?.[0];
        event.currentTarget.value = '';
        if (file) void run(async () => { setRows([]); setRows(await readLoraDataset(file)); });
      }} /></label>
      <small>Each line needs a prompt and a completion. Use train, val, or test in the optional split field. Forge holds test examples locally and makes a seeded validation split when the field is omitted.</small>
      {rows.length > 0 && <p role="status">{split.filter(item => item.split === 'train').length} training · {split.filter(item => item.split === 'val').length} validation · {split.filter(item => item.split === 'test').length} held-out</p>}
      <div className="field-grid">
        <NumberField label="Steps" value={config.steps} update={edit('steps')} min={1} max={2000} />
        <NumberField label="Rank" value={config.rank} update={edit('rank')} min={2} max={32} />
        <NumberField label="Max tokens" value={config.maxTokens} update={edit('maxTokens')} min={64} max={1024} />
        <NumberField label="Random seed" value={config.seed} update={edit('seed')} min={0} max={2147483600} />
        <NumberField label="Learning rate" value={config.learningRate} update={edit('learningRate')} min={0.000001} max={0.01} step={0.000001} />
      </div>
      <p className="muted">Open the notebook in Colab and select a runtime. The notebook uploads the job to that runtime when you choose the file.</p>
      <div className="row-actions">
        <button className="button primary" disabled={busy || !split.length} onClick={() => { void run(async () => {
          download(await loraJob(split, config), 'project.forge-lora');
        }); }}><ArrowDownToLine size={16} /> Download training job</button>
        <button className="button" onClick={() => download(loraNotebook(), 'forge-lora.ipynb', 'application/json')}><ArrowDownToLine size={16} /> Download Colab notebook</button>
      </div>
      <label>Import LoRA result (ZIP)<input type="file" accept=".zip,application/zip" disabled={busy} onChange={event => {
        const file = event.currentTarget.files?.[0];
        event.currentTarget.value = '';
        if (file) void run(async () => { setReport(undefined); setReport(await readLoraReport(file)); });
      }} /></label>
      <button className="button" onClick={() => download(ggufNotebook(), 'forge-gguf.ipynb', 'application/json')}>
        <ArrowDownToLine size={16} /> Download GGUF conversion notebook
      </button>
      {error && <p role="alert" className="negative">{error}</p>}
      {report && <section className="form-stack" aria-label="LoRA training report">
        <h3>Training report</h3>
        <dl className="shortcuts">
          <div><dt>Validation loss before</dt><dd>{report.baselineValidationLoss.toFixed(3)}</dd></div>
          <div><dt>Validation loss after</dt><dd>{report.validationLoss.toFixed(3)}</dd></div>
          <div><dt>Training / validation examples</dt><dd>{report.trainCount} / {report.validationCount}</dd></div>
          <div><dt>Training steps</dt><dd>{report.steps}</dd></div>
          <div><dt>Trainable parameters</dt><dd>{report.trainableParameters.toLocaleString()}</dd></div>
          <div><dt>Runtime</dt><dd>{report.device.toUpperCase()}</dd></div>
        </dl>
        <MetricsChart series={[{ label: 'Training loss', color: '--accent', values: report.losses }]} label="Response loss by step" />
      </section>}
    </div>}
    </div>
  </Modal>;
}
