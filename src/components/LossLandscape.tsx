import { useEffect, useRef, useState } from 'react';
import { errorMessage, type Project, type Run } from '../domain';
import { analyzeCheckpoint } from '../ml/analysis-session';
import type { LossLandscapeReport } from '../ml/protocol';

function LossPlot({ report }: { report: LossLandscapeReport }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const low = Math.min(...report.values);
  const high = Math.max(...report.values);
  const center = report.values[(report.values.length - 1) / 2];
  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    report.values.forEach((value, index) => {
      const relative = (value - low) / (high - low || 1);
      context.fillStyle = `rgb(${Math.round(34 + 206 * relative)}, ${Math.round(117 + 36 * relative)}, ${Math.round(161 - 118 * relative)})`;
      context.fillRect(index % report.steps, Math.floor(index / report.steps), 1, 1);
    });
  }, [report, low, high]);
  const radius = `${report.radius * 100}%`;
  return <figure className="boundary-figure">
    <figcaption>Validation loss across two kernel directions</figcaption>
    <div className="boundary-plot">
      <ol className="boundary-scale boundary-y" aria-label="Second kernel direction"><li>+{radius}</li><li>−{radius}</li></ol>
      <canvas ref={canvas} role="img" width={report.steps} height={report.steps} aria-label="Validation loss landscape" />
      <ol className="boundary-scale boundary-x" aria-label="First kernel direction"><li>−{radius}</li><li>+{radius}</li></ol>
    </div>
    <dl className="shortcuts">
      <div><dt>Lowest loss</dt><dd>{low.toFixed(4)}</dd></div>
      <div><dt>Checkpoint loss</dt><dd>{center.toFixed(4)}</dd></div>
      <div><dt>Highest loss</dt><dd>{high.toFixed(4)}</dd></div>
    </dl>
    <small>{report.samples} validation rows · {report.kernel}</small>
  </figure>;
}

export default function LossLandscape({ project, run }: { project: Project; run: Run }) {
  const active = useRef<AbortController | null>(null);
  const [report, setReport] = useState<LossLandscapeReport>();
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState('');
  useEffect(() => () => active.current?.abort(), []);

  async function plot() {
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    setFailure('');
    try {
      const analysis = await analyzeCheckpoint(run, checkpoint => ({
        type: 'landscape', checkpoint, run, project: { ...project, runs: [], tests: [] },
      }), controller.signal);
      if (analysis.type === 'landscape') setReport(analysis.report);
    } catch (error) { if (!controller.signal.aborted) setFailure(errorMessage(error)); }
    finally {
      active.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return <section className="panel padding" aria-label="Loss landscape">
    <details><summary>Advanced loss landscape</summary>
      <div className="form-stack top-gap">
        <p className="muted">Vary the first dense kernel around this checkpoint and measure loss on up to 24 validation rows.</p>
        <button className="button small" disabled={busy} onClick={() => { void plot(); }}>Plot validation loss</button>
        {busy && <p role="status">Measuring validation loss…</p>}
        {failure && <p role="alert" className="negative">{failure}</p>}
        {report && <LossPlot report={report} />}
      </div>
    </details>
  </section>;
}
