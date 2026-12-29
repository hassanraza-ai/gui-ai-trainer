import { definitions } from '../data/glossary';
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, ChartNoAxesCombined, Download, FlaskConical, Printer } from 'lucide-react';
import Papa from 'papaparse';
import { Empty, type Log, type UpdateProject } from '../App';
import { datasetHash } from '../data/dataset';
import { download, safeFilename } from '../data/download';
import { errorMessage, isAudio, isDetection, isImage, isRegression, isSegmentation, isPose, type Prediction, type Project, type Run } from '../domain';
import { classification, regression, thresholdMetrics } from '../ml/metrics';
import { askWorker, getRunCheckpoint, newModelWorker } from '../ml/session';
import type { FeatureImportance, WorkerResponse } from '../ml/protocol';
import { AudioClip } from './AudioClip';
import { AssetImage } from './media';
import { MetricsChart } from './MetricsChart';
import { Calibration } from './Calibration';
import { RunComparison } from './RunComparison';
import { DetectedObjects } from './DetectedObjects';
import { detectionMetrics } from '../detection/metrics';
import { maskMetrics } from '../segmentation/masks';
import { MaskOverlay } from './MaskOverlay';
import { PoseOverlay } from './PoseOverlay';
import { poseMetrics } from '../pose/points';

const percent = (value: number) => `${(100 * value).toFixed(1)}%`;
const fixed = (value: number | null) => value === null ? '—' : value.toFixed(3);

const DecisionBoundary = lazy(() => import('./DecisionBoundary'));
const FilterInspector = lazy(() => import('./FilterInspector'));
const LossLandscape = lazy(() => import('./LossLandscape'));

function stats(run: Run, predictions: Prediction[], threshold: number) {
  if (isPose(run.task)) {
    const { pck, error } = poseMetrics(predictions, run.labels.length);
    return [{ label: 'PCK@0.10', value: pck === null ? '—' : percent(pck) },
      { label: 'Mean landmark error', value: error === null ? '—' : percent(error) }];
  }
  if (isSegmentation(run.task)) {
    const metrics = maskMetrics(predictions, run.labels.length);
    return [{ label: 'Mean foreground IoU', value: metrics.meanIou === null ? '—' : percent(metrics.meanIou) },
      { label: 'Mean foreground Dice', value: metrics.meanDice === null ? '—' : percent(metrics.meanDice) },
      { label: 'Pixel accuracy', value: metrics.accuracy === null ? '—' : percent(metrics.accuracy) }];
  }
  if (isDetection(run.task)) {
    const metrics = detectionMetrics(predictions.map(item => ({ predicted: item.objects ?? [], expected: item.truth ?? [] })), run.labels.length, threshold);
    return [{ label: 'mAP@0.50', value: metrics.map50 === null ? '—' : percent(metrics.map50) },
      { label: 'mAP@0.50–0.95', value: metrics.map === null ? '—' : percent(metrics.map) },
      { label: 'Precision', value: percent(metrics.precision) }, { label: 'Recall', value: percent(metrics.recall) }];
  }
  if (isRegression(run.task)) {
    const result = regression(predictions);
    return [{ label: 'MAE', value: fixed(result.mae) }, { label: 'RMSE', value: fixed(result.rmse) }, { label: 'R²', value: fixed(result.r2) }, { label: 'Evaluated examples', value: String(predictions.length) }];
  }
  const multi = run.task === 'image-multilabel';
  const result = classification(predictions, run.labels.length, multi, threshold);
  return [
    { label: multi ? 'Exact-match accuracy' : 'Accuracy', value: percent(result.accuracy) },
    { label: 'Macro precision', value: percent(result.precision) },
    { label: multi ? 'Macro recall' : 'Balanced accuracy', value: percent(result.recall) },
    { label: 'Macro F1', value: percent(result.macroF1) },
  ];
}

export default function EvaluateStudio({ project, update, log, next, train }: { project: Project; update: UpdateProject; log: Log; next: () => void; train: () => void }) {
  const runs = project.runs.filter(run => run.checkpoint !== undefined);
  const [selected, setSelected] = useState('');
  const [compare, setCompare] = useState('');
  const [group, setGroup] = useState('');
  const [threshold, setThreshold] = useState(0.5);
  const [positive, setPositive] = useState<number>();
  const [binaryThreshold, setBinaryThreshold] = useState(0.5);
  const [normalized, setNormalized] = useState(false);
  const [cell, setCell] = useState<[number, number]>();
  const [order, setOrder] = useState('confident');
  const [labelSort, setLabelSort] = useState<'name' | 'recall' | 'support'>('name');
  const [busy, setBusy] = useState('');
  const [noise, setNoise] = useState(0.1);
  const [challenge, setChallenge] = useState<{ key: string; report: FeatureImportance }>();
  const [importance, setImportance] = useState<{ key: string; report: FeatureImportance }>();
  const worker = useRef<Worker | null>(null);
  const run = runs.find(item => item.id === selected) ?? runs[0];
  const supervised = useMemo(() => run?.predictions ?? [], [run?.predictions]);
  const examples = useMemo(() => group ? supervised.filter(item => item.group === group) : supervised, [group, supervised]);
  const groups = [...new Set(supervised.flatMap(item => item.group ? [item.group] : []))];
  const multi = run?.task === 'image-multilabel';
  const isReg = run && isRegression(run.task);
  const detection = run && isDetection(run.task);
  const segmentation = run && isSegmentation(run.task);
  const pose = run && isPose(run.task);
  const landmarks = useMemo(() => run && pose && examples.length ? poseMetrics(examples, run.labels.length) : undefined, [run, pose, examples]);
  const accuracy = useMemo(() => run && !isReg && !detection && !segmentation && !pose ? classification(examples, run.labels.length, multi, threshold) : undefined, [run, isReg, detection, segmentation, pose, examples, multi, threshold]);
  const binary = !multi && run?.labels.length === 2;
  const thresholdLabel = positive !== undefined && run?.labels[positive] ? positive : binary ? 1 : 0;
  const trialThreshold = binary ? binaryThreshold : threshold;
  const thresholdResult = accuracy && examples.length > 0 && (binary || multi)
    ? thresholdMetrics(examples, thresholdLabel, trialThreshold) : undefined;
  const errors = accuracy?.examples.filter(item => cell ? item.expected.includes(cell[0]) && item.result.includes(cell[1]) : !item.matched)
    .sort((a, b) => order === 'loss' ? b.loss - a.loss : order === 'uncertain' ? a.confidence - b.confidence : b.confidence - a.confidence);
  const detectionReport = useMemo(() => run && detection && examples.length ? detectionMetrics(examples.map(item => ({
    predicted: item.objects ?? [], expected: item.truth ?? [],
  })), run.labels.length, threshold) : undefined, [run, detection, examples, threshold]);
  const masks = useMemo(() => run && segmentation && examples.length ? maskMetrics(examples, run.labels.length) : undefined, [run, segmentation, examples]);
  const residuals = isReg ? regression(examples).examples.toSorted((a, b) => Math.abs(b.residual) - Math.abs(a.residual)) : [];
  const candidates = runs.filter(item => item.id !== run?.id && item.predictions?.length);
  const comparison = candidates.find(item => item.id === compare);
  const best = run?.bestEpoch ?? run?.checkpoint;

  const importanceKey = run && `${run.id}/${best}/${run.datasetHash}`;
  const result = importanceKey && challenge?.key === importanceKey ? challenge.report : undefined;
  const explanation = importanceKey && importance?.key === importanceKey ? importance.report : undefined;

  useEffect(() => () => { worker.current?.terminate(); }, []);

  async function explainTable(amount?: number) {
    if (busy || !run || !importanceKey) return;
    if (amount === undefined) setImportance(undefined);
    else setChallenge(undefined);
    setBusy('Loading checkpoint…');
    let instance: Worker | undefined;
    try {
      if (await datasetHash(project) !== run.datasetHash) throw new Error('The dataset changed. Restore its validation rows or train a new checkpoint.');
      const checkpoint = await getRunCheckpoint(run);
      instance = newModelWorker();
      worker.current = instance;
      const report = await new Promise<FeatureImportance>((resolve, reject) => {
        instance!.onmessage = (event: MessageEvent<WorkerResponse>) => {
          const data = event.data;
          if (data.type === 'importance') resolve(data.report);
          if (data.type === 'progress') setBusy(data.message);
          if (data.type === 'error') reject(new Error(data.message));
        };
        instance!.onerror = event => reject(new Error(event.message || 'Feature importance worker stopped.'));
        askWorker(instance!, { type: 'importance', project, run, checkpoint, noise: amount });
      });
      if (amount === undefined) setImportance({ key: importanceKey, report });
      else setChallenge({ key: importanceKey, report });
    } catch (error) { log(errorMessage(error), 'error'); }
    finally { instance?.terminate(); worker.current = null; setBusy(''); }
  }

  async function evaluateTest() {
    if (busy || !run) return;
    setBusy('Loading checkpoint…');
    let instance: Worker | undefined;
    try {
      if (await datasetHash(project) !== run.datasetHash) throw new Error('The dataset changed after this run. Restore the same dataset or train a new model to evaluate its test split.');
      const checkpoint = await getRunCheckpoint(run);
      instance = newModelWorker();
      worker.current = instance;
      const result = await new Promise<Prediction[]>((resolve, reject) => {
        instance!.onmessage = (event: MessageEvent<WorkerResponse>) => {
          const data = event.data;
          if (data.type === 'score') resolve(data.predictions);
          if (data.type === 'error') reject(new Error(data.message));
          if (data.type === 'progress') setBusy(data.message);
        };
        instance!.onerror = event => reject(new Error(event.message || 'Evaluation worker stopped.'));
        askWorker(instance!, { type: 'score', run, project: { ...project, model: run.model, config: run.config }, checkpoint });
      });
      update(value => ({ ...value, runs: value.runs.map(item => item.id === run.id ? {
        ...item, evaluatedOn: 'test', holdoutUses: (item.holdoutUses ?? 0) + 1, predictions: result,
      } : item) }), false);
      setGroup('');
      setCell(undefined);
      log(`Evaluated ${result.length} held-out examples.`, 'success');
    } catch (error) { log(errorMessage(error), 'error'); }
    finally { instance?.terminate(); worker.current = null; setBusy(''); }
  }

  if (!run) return <Empty icon={<ChartNoAxesCombined size={27} />} title="Train a model to evaluate" description="A completed epoch gives you a checkpoint and predictions to inspect." action={<button className="button primary" onClick={train}>Open Training <ArrowRight size={16} /></button>} />;

  function saveReport(format: 'json' | 'csv') {
    if (!run) return;
    const name = `${safeFilename(project.name)}-${safeFilename(run.name)}-evaluation`;
    if (format === 'json') {
      download(JSON.stringify({
        task: run.task, split: run.evaluatedOn, labels: run.labels, threshold, metrics: stats(run, examples, threshold),
        calibration: accuracy && !multi ? { error: accuracy.calibration, bins: accuracy.buckets } : undefined,
        thresholdTuning: thresholdResult && { label: run.labels[thresholdLabel].name, threshold: trialThreshold, ...thresholdResult },
        examples,
      }, null, 2), `${name}.json`, 'application/json');
    } else {
      download(Papa.unparse(examples.map(item => ({ example: item.name, actual: JSON.stringify(item.actualMask ?? item.truth ?? item.actual), prediction: JSON.stringify(item.mask ?? item.objects ?? item.values), source: item.group ?? '' })), { escapeFormulae: true }), `${name}.csv`, 'text/csv');
    }
  }

  const labelName = (ids: number[]) => ids.map(index => run.labels[index]?.name ?? 'Unknown').join(', ') || 'None';
  return <div className="studio-grid evaluate-studio">
    <div className="flow-stack">
      <section className="panel padding">
        <div className="section-title"><div><h2>Evaluation summary</h2><p>{run.evaluatedOn === 'test' ? 'Held-out test split' : run.evaluatedOn === 'val' ? 'Validation split' : run.evaluatedOn === 'train' ? 'Training split' : 'Latest epoch preview'} · Checkpoint {best} · {examples.length} examples</p></div><button className="button primary" onClick={next}>Open Play <ArrowRight size={16} /></button></div>
        {!examples.length ? <p className="muted">Predictions will appear when this checkpoint has been evaluated.</p> : <div className="stat-tiles">{stats(run, examples, threshold).map(item => <div className="panel stat-tile" key={item.label}><small title={definitions[item.label]}>{item.label}</small><strong>{item.value}</strong></div>)}</div>}
        {accuracy && examples.length > 0 && <div className="row-actions top-gap">
          {!multi && <span className="tag">Top-3 {percent(accuracy.topThree)}</span>}
          <span className="tag">Micro F1 {percent(accuracy.microF1)}</span><span className="tag">Weighted F1 {percent(accuracy.weightedF1)}</span>
          {!multi && <span className="tag">Calibration error {percent(accuracy.calibration)}</span>}
        </div>}
      </section>
      {run.model.layers.some(layer => !layer.disabled && (layer.type === 'conv' || layer.type === 'depthwise')) &&
        <Suspense fallback={<p role="status">Opening convolution filters…</p>}>
          <FilterInspector key={`${run.id}:${best}`} run={run} />
        </Suspense>}
      {comparison && <RunComparison run={run} baseline={comparison} group={group} threshold={threshold} />}
      {run.task === 'tabular-classification' && run.preprocess?.kind === 'table' &&
        run.preprocess.features.filter(feature => feature.kind === 'number').length >= 2 &&
        <Suspense fallback={<p role="status">Opening decision boundary…</p>}>
          <DecisionBoundary key={`${run.id}:${best}`} run={run} />
        </Suspense>}
      {run.preprocess?.kind === 'table' && <Suspense fallback={<p role="status">Opening loss landscape…</p>}>
        <LossLandscape key={`${run.id}:${best}`} project={project} run={run} />
      </Suspense>}
      {run.preprocess?.kind === 'table' && <section className="panel padding form-stack" aria-label="Robustness check">
        <h2>Robustness check</h2>
        <p className="muted">Compare the same checkpoint on up to 64 validation rows before and after adding seeded numeric noise. Labels and categories stay fixed.</p>
        {run.preprocess.features.some(feature => feature.kind === 'number') ? <>
          <label>Noise range<select value={noise} disabled={!!busy} onChange={event => { setNoise(Number(event.target.value)); setChallenge(undefined); }}>
            {[0.05, 0.1, 0.25, 0.5].map(value => <option value={value} key={value}>±{value * 100}% of training scale</option>)}
          </select></label>
          <button className="button small" disabled={!!busy} onClick={() => { void explainTable(noise); }}>Test numeric noise</button>
          {result?.stress && <div className="notice" role="status">
            <strong>{isReg ? 'MAE' : 'Accuracy'} · {isReg ? fixed(result.baseline) : percent(result.baseline)} → {isReg ? fixed(result.stress.score) : percent(result.stress.score)}</strong>
            <p>Change · {isReg ? fixed(result.stress.score - result.baseline) : fixed(100 * (result.stress.score - result.baseline)) + ' percentage points'}</p>
            <small>{result.samples} validation rows · ±{result.stress.amount * 100}% · seed {result.stress.seed}</small>
          </div>}
        </> : <p>Add numeric features to a new run to test numeric noise.</p>}
      </section>}
      {run.preprocess?.kind === 'table' && <section className="panel padding form-stack" aria-label="Feature importance">
        <div className="section-title"><div><h2>Feature importance</h2><p>Measure how each shuffled column affects this checkpoint on validation rows.</p></div></div>
        <button className="button small" disabled={!!busy || !project.samples.some(sample => sample.split === 'val' && !sample.excluded)}
          onClick={() => { void explainTable(); }}>Measure feature importance</button>
        {explanation && <>
          <p className="muted">{explanation.samples} validation rows · Baseline {isReg ? `MAE ${fixed(explanation.baseline)}` : `accuracy ${percent(explanation.baseline)}`}</p>
          <div className="table-wrap"><table aria-label="Permutation importance">
            <thead><tr><th scope="col">Column</th><th scope="col">{isReg ? 'MAE increase' : 'Accuracy decrease'}</th></tr></thead>
            <tbody>{explanation.features.map(item => <tr key={item.name}><th scope="row">{item.name}</th>
              <td>{isReg ? fixed(item.change) : `${(item.change * 100).toFixed(1)} pp`}</td></tr>)}</tbody>
          </table></div>
        </>}
      </section>}
      {landmarks && <section className="panel padding">
        <div className="section-title"><div><h2>Pose results</h2><p>PCK counts predictions within 10% of the resized image diagonal. White rings mark the annotations.</p></div></div>
        <div className="table-wrap"><table aria-label="Per-landmark pose metrics"><thead><tr><th>Landmark</th><th>Annotations</th><th>PCK@0.10</th></tr></thead>
          <tbody>{landmarks.perLandmark.map((item, index) => <tr key={run.labels[index].id}><th scope="row">{run.labels[index].name}</th>
            <td>{item.support}</td><td>{item.pck === null ? '—' : percent(item.pck)}</td></tr>)}</tbody></table></div>
        <div className="sample-grid top-gap">{examples.slice(0, 16).flatMap(item => {
          const sample = project.samples.find(entry => entry.id === item.sampleId);
          return sample ? [<article className="sample-card" key={sample.id}>
            <div className="detection-frame"><AssetImage hash={sample.hash} alt={sample.name} />
              <PoseOverlay labels={run.labels} points={item.values} actual={item.actual} label="Annotated and predicted pose landmarks" /></div>
            <div className="sample-copy"><strong>{sample.name}</strong></div>
          </article>] : [];
        })}</div>
      </section>}
      {masks && <section className="panel padding">
        <div className="section-title"><div><h2>Segmentation results</h2><p>Per-class overlap and examples with predicted masks.</p></div></div>
        <div className="table-wrap"><table aria-label="Per-class segmentation metrics"><thead><tr><th>Class</th><th>Annotated pixels</th><th>IoU</th><th>Dice</th></tr></thead>
          <tbody>{masks.perClass.map(item => <tr key={item.label}><th scope="row">{item.label ? run.labels[item.label - 1].name : 'Background'}</th>
            <td>{item.count}</td><td>{item.iou === null ? '—' : percent(item.iou)}</td><td>{item.dice === null ? '—' : percent(item.dice)}</td></tr>)}</tbody>
        </table></div>
        <div className="sample-grid top-gap">{examples.slice(0, 16).flatMap(item => {
          const sample = project.samples.find(entry => entry.id === item.sampleId);
          return sample && item.mask ? [<article className="sample-card" key={sample.id}>
            <div className="detection-frame"><AssetImage hash={sample.hash} alt={sample.name} /><MaskOverlay labels={run.labels} mask={item.mask} /></div>
            <div className="sample-copy"><strong>{sample.name}</strong></div>
          </article>] : [];
        })}</div>
      </section>}
      {detectionReport && <section className="panel padding">
        <div className="section-title"><div><h2>Detection results</h2><p>Dashed boxes are annotations. Solid boxes are predictions at the selected confidence.</p></div></div>
        <div className="table-wrap"><table aria-label="Per-class detection metrics"><thead><tr><th>Class</th><th>Objects</th><th>AP@0.50</th><th>AP@0.50–0.95</th></tr></thead>
          <tbody>{detectionReport.perClass.map(item => <tr key={run.labels[item.label].id}><th scope="row">{run.labels[item.label].name}</th><td>{item.support}</td><td>{item.ap50 === null ? '—' : percent(item.ap50)}</td><td>{item.ap === null ? '—' : percent(item.ap)}</td></tr>)}</tbody>
        </table></div>
        <div className="sample-grid top-gap">{examples.slice(0, 16).flatMap(item => {
          const sample = project.samples.find(entry => entry.id === item.sampleId);
          return sample ? [<article className="sample-card" key={sample.id}>
            <div className="detection-frame"><AssetImage hash={sample.hash} alt={sample.name} /><DetectedObjects labels={run.labels} predicted={(item.objects ?? []).filter(box => box.score >= threshold)} expected={item.truth} /></div>
            <div className="sample-copy"><strong>{sample.name}</strong><small>{item.truth?.length ?? 0} objects annotated</small></div>
          </article>] : [];
        })}</div>
      </section>}
      {accuracy && examples.length > 0 && <>
        {!multi && <section className="panel padding">
          <div className="section-title"><div><h2>Confusion matrix</h2><p>Rows are actual classes. Columns are predictions.</p></div><label className="checkline"><input type="checkbox" checked={normalized} onChange={event => setNormalized(event.target.checked)} /> Normalize rows</label></div>
          <div className="table-wrap"><table className="matrix"><thead><tr><th scope="col">Actual</th>{run.labels.map(label => <th scope="col" key={label.id}>{label.name}</th>)}</tr></thead>
            <tbody>{accuracy.matrix.map((row, index) => {
              const total = row.reduce((sum, value) => sum + value, 0);
              return <tr key={run.labels[index].id}><th scope="row">{run.labels[index].name}</th>{row.map((count, col) => {
                const fraction = total ? count / total : 0;
                return <td key={col}><button type="button" aria-pressed={cell?.[0] === index && cell?.[1] === col} aria-label={`Actual ${run.labels[index].name}, predicted ${run.labels[col].name}: ${count}`} onClick={() => setCell(cell?.[0] === index && cell?.[1] === col ? undefined : [index, col])}
                  style={{ background: `color-mix(in srgb, var(--${index === col ? 'green' : 'accent'}) ${Math.round(fraction * 27)}%, var(--surface))` }}>{normalized ? percent(fraction) : count}</button></td>;
              })}</tr>;
            })}</tbody></table></div>
        </section>}
        <section className="panel padding">
          <div className="section-title"><h2>Per-class metrics</h2><select className="compact-select" aria-label="Sort classes" value={labelSort} onChange={event => setLabelSort(event.target.value as typeof labelSort)}><option value="name">Class name</option><option value="support">Support</option><option value="recall">Lowest recall</option></select></div>
          <div className="table-wrap"><table><thead><tr>{['Class', 'Examples', 'Precision', 'Recall', 'F1', ...(multi ? ['False positives', 'False negatives'] : [])].map(item => <th key={item} scope="col" title={definitions[item]}>{item}</th>)}</tr></thead><tbody>
            {accuracy.perClass.map((item, index) => ({ ...item, label: run.labels[index] })).sort((a, b) => labelSort === 'support' ? b.support - a.support : labelSort === 'recall' ? a.recall - b.recall : a.label.name.localeCompare(b.label.name)).map(item =>
              <tr key={item.label.id}><th scope="row">{item.label.name}</th><td>{item.support}</td><td>{percent(item.precision)}</td><td>{percent(item.recall)}</td><td>{percent(item.f1)}</td>{multi && <><td>{item.falsePositive}</td><td>{item.falseNegative}</td></>}</tr>)}
          </tbody></table></div>
        </section>
        <section className="panel padding"><div className="section-title"><div><h2>Confidence distribution</h2><p>Highest predicted probability per example.</p></div></div><div className="histogram">
          {accuracy.buckets.map((bucket, index) => <div key={index} title={`${index * 10}–${(index + 1) * 10}%: ${bucket.total} examples`}><strong>{bucket.total}</strong><span style={{ height: `${100 * bucket.total / Math.max(1, ...accuracy.buckets.map(item => item.total))}px` }} /><small>{index * 10}%</small></div>)}
        </div></section>
        {!multi && <Calibration buckets={accuracy.buckets} />}
        {thresholdResult && <section className="panel padding form-stack">
          <div className="section-title"><div><h2>Threshold tuning</h2><p>Measure precision and recall for one label at the selected threshold.</p></div></div>
          <label>Positive label<select value={thresholdLabel} onChange={event => setPositive(Number(event.target.value))}>
            {run.labels.map((label, index) => <option key={label.id} value={index}>{label.name}</option>)}
          </select></label>
          <label>Probability threshold <strong className="mono">{percent(trialThreshold)}</strong>
            <input type="range" min={0.05} max={0.95} step={0.05} value={trialThreshold}
              onChange={event => (binary ? setBinaryThreshold : setThreshold)(Number(event.target.value))} />
          </label>
          <ul className="health-list" aria-label="Threshold measurements">
            <li><span>Precision</span><strong>{percent(thresholdResult.precision)}</strong></li>
            <li><span>Recall</span><strong>{percent(thresholdResult.recall)}</strong></li>
            <li><span>False positives</span><strong>{thresholdResult.falsePositive}</strong></li>
            <li><span>False negatives</span><strong>{thresholdResult.falseNegative}</strong></li>
          </ul>
        </section>}
        <section className="panel padding">
          <div className="section-title"><div><h2>{cell ? `${run.labels[cell[0]].name} → ${run.labels[cell[1]].name}` : 'Error gallery'}</h2><p>{errors?.length ?? 0} matching examples</p></div>
            <div className="row-actions">{cell && <button className="button small" onClick={() => setCell(undefined)}>Clear cell filter</button>}<select className="compact-select" aria-label="Sort errors" value={order} onChange={event => setOrder(event.target.value)}><option value="confident">Most confident</option><option value="uncertain">Lowest confidence</option><option value="loss">Highest loss</option></select></div>
          </div>
          {!errors?.length ? <p className="muted">There are no examples in this view.</p> : <div className="sample-grid">{errors.slice(0, 48).map(item => {
            const sample = project.samples.find(candidate => candidate.id === item.sampleId);
            return <article className="sample-card" key={item.sampleId}>
              {isAudio(run.task) && sample && <AudioClip hash={sample.hash} />}
              {isImage(run.task) && sample && <div className="sample-media"><AssetImage hash={sample.hash} alt={item.name} /></div>}
              <div className="sample-copy"><strong title={item.name}>{item.name}</strong><small>Actual: {labelName(item.expected)}</small><small>Predicted: {labelName(item.result)}</small><small>{percent(item.confidence)} confidence{order === 'loss' && ` · Loss ${fixed(item.loss)}`}</small></div>
            </article>;
          })}</div>}
        </section>
      </>}
      {isReg && residuals.length > 0 && <section className="panel padding">
        <div className="section-title"><div><h2>Prediction errors</h2><p>Residuals in evaluation order. The table shows the largest absolute errors.</p></div></div>
        <MetricsChart series={[{ label: 'Prediction − actual', color: '--accent', values: regression(examples).examples.slice(0, 400).map(item => item.residual) }]} label="Regression residuals by example" />
        <div className="table-wrap"><table><thead><tr><th>Example</th><th>Actual</th><th>Prediction</th><th>Residual</th></tr></thead>
          <tbody>{residuals.slice(0, 24).map(item => <tr key={item.sampleId}><td>{item.name}</td><td>{fixed(item.actual[0])}</td><td>{fixed(item.values[0])}</td><td>{fixed(item.residual)}</td></tr>)}</tbody></table></div>
      </section>}
    </div>
    <aside className="flow-stack report-controls">
      <section className="panel padding form-stack"><h2>Evaluate a run</h2>
        <label>Run<select value={run.id} onChange={event => { setSelected(event.target.value); setGroup(''); setCell(undefined); setPositive(undefined); }} disabled={Boolean(busy)}>{runs.map(item => <option value={item.id} key={item.id}>{item.name}</option>)}</select></label>
        {groups.length > 0 && <label>Source group<select value={group} onChange={event => { setGroup(event.target.value); setCell(undefined); }}><option value="">All groups</option>{groups.map(item => <option key={item}>{item}</option>)}</select></label>}
        {detection && <label>Detection confidence <strong className="mono">{threshold.toFixed(2)}</strong><input type="range" min={0.05} max={0.95} step={0.05} value={threshold} onChange={event => setThreshold(Number(event.target.value))} /></label>}
        <button className="button" disabled={Boolean(busy) || !project.samples.some(item => item.split === 'test' && !item.excluded) || ['running', 'paused'].includes(run.status)} onClick={() => { void evaluateTest(); }}><FlaskConical size={16} /> Evaluate test split</button>
        {busy && <p className="muted" role="status">{busy}</p>}
        <small>Test set used {run.holdoutUses ?? 0} times for this run.</small>
        {(run.holdoutUses ?? 0) >= 3 && <p className="notice">This run has been evaluated on the test set at least three times. Use the validation split to tune the model and reserve the test split for final evaluation.</p>}
      </section>
      {candidates.length > 0 && <section className="panel padding form-stack"><h2>Compare runs</h2><label>Compare with<select value={comparison?.id ?? ''} onChange={event => setCompare(event.target.value)}><option value="">Choose a run</option>{candidates.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label></section>}
      <section className="panel padding form-stack"><h2>Evaluation report</h2><div className="row-actions">
        <button className="button small" disabled={!examples.length} onClick={() => saveReport('csv')}><Download size={15} /> CSV</button>
        <button className="button small" disabled={!examples.length} onClick={() => saveReport('json')}><Download size={15} /> JSON</button>
        <button className="button small" disabled={!examples.length} onClick={() => window.print()}><Printer size={15} /> Print</button>
      </div></section>
    </aside>
  </div>;
}
