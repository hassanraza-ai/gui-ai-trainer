import { useEffect, useRef, useState } from 'react';
import { errorMessage, type Run } from '../domain';
import type { BoundaryReport, WorkerResponse } from '../ml/protocol';
import { askWorker, getRunCheckpoint, newModelWorker } from '../ml/session';

const number = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 4 });

function BoundaryPlot({ report, labels }: { report: BoundaryReport; labels: Run['labels'] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const totals = labels.map(() => 0);
  for (const label of report.cells) totals[label]++;
  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    report.cells.forEach((label, index) => {
      context.fillStyle = labels[label]?.color ?? '#777777';
      context.fillRect(index % report.steps, Math.floor(index / report.steps), 1, 1);
    });
  }, [labels, report]);
  return <figure className="boundary-figure">
    <figcaption>{report.y} by {report.x}</figcaption>
    <div className="boundary-plot">
      <ol className="boundary-scale boundary-y" aria-label={`${report.y} range`}>
        <li>{number.format(report.rangeY[1])}</li><li>{number.format(report.rangeY[0])}</li>
      </ol>
      <canvas ref={canvas} role="img" width={report.steps} height={report.steps} aria-label="Predicted classes across the decision boundary grid" />
      <ol className="boundary-scale boundary-x" aria-label={`${report.x} range`}>
        <li>{number.format(report.rangeX[0])}</li><li>{number.format(report.rangeX[1])}</li>
      </ol>
    </div>
    <ul className="health-list" aria-label="Grid cells by predicted class">
      {labels.map((label, index) => <li key={label.id}>
        <span className="boundary-label"><span aria-hidden="true" style={{ backgroundColor: label.color }} />{label.name}</span>
        <strong>{Math.round(1000 * totals[index] / report.cells.length) / 10}%</strong>
      </li>)}
    </ul>
  </figure>;
}

export default function DecisionBoundary({ run }: { run: Run }) {
  const features = run.preprocess?.kind === 'table' ? run.preprocess.features.filter(feature => feature.kind === 'number') : [];
  const [x, setX] = useState(features[0]?.name ?? '');
  const [y, setY] = useState(features[1]?.name ?? '');
  const [report, setReport] = useState<BoundaryReport>();
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState('');
  const worker = useRef<Worker | null>(null);
  useEffect(() => () => { worker.current?.terminate(); worker.current = null; }, []);

  async function plot() {
    if (worker.current) return;
    setFailure('');
    setReport(undefined);
    let instance: Worker;
    try { instance = newModelWorker(); }
    catch (error) { setFailure(errorMessage(error)); return; }
    worker.current = instance;
    setBusy(true);
    function finish() {
      if (worker.current !== instance) return;
      worker.current = null;
      instance.terminate();
      setBusy(false);
    }
    try {
      const checkpoint = await getRunCheckpoint(run);
      if (worker.current !== instance) return;
      instance.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
        if (data.type === 'boundary') { setReport(data.report); finish(); }
        if (data.type === 'error') { setFailure(data.message); finish(); }
      };
      instance.onerror = () => { setFailure('The decision boundary worker stopped.'); finish(); };
      askWorker(instance, { type: 'boundary', run, checkpoint, x, y });
    } catch (error) { finish(); setFailure(errorMessage(error)); }
  }

  return <section className="panel padding form-stack" aria-label="Decision boundary">
    <div><h2>Decision boundary</h2><p className="muted">Vary two numeric features. Other numeric inputs use their training mean and categories use the unknown value.</p></div>
    <div className="field-grid">
      <label className="field">Horizontal feature<select value={x} disabled={busy} onChange={event => { setX(event.target.value); setReport(undefined); }}>
        {features.map(feature => <option value={feature.name} key={feature.name} disabled={feature.name === y}>{feature.name}</option>)}
      </select></label>
      <label className="field">Vertical feature<select value={y} disabled={busy} onChange={event => { setY(event.target.value); setReport(undefined); }}>
        {features.map(feature => <option value={feature.name} key={feature.name} disabled={feature.name === x}>{feature.name}</option>)}
      </select></label>
    </div>
    <button className="button small" disabled={busy} onClick={() => { void plot(); }}>Plot decision boundary</button>
    {busy && <p role="status">Calculating predicted classes…</p>}
    {failure && <p role="alert" className="negative">{failure}</p>}
    {report && <BoundaryPlot report={report} labels={run.labels} />}
  </section>;
}
