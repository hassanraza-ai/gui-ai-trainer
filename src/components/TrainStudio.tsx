import { definitions } from '../data/glossary';
import { lazy, Suspense, useState } from 'react';
import { Activity, ArrowRight, Cloud, Cpu, Gauge, GitFork, Pause, Play, Square, Timer } from 'lucide-react';
import { Empty, type Log, type UpdateProject } from '../App';
import { datasetHealth } from '../data/dataset';
import { formatBytes, isDetection, isRegression, isSegmentation, isPose, type Epoch, type Project, type Run, type TrainConfig } from '../domain';
import { mobileSearchError, type TrainingSession } from '../ml/session';
import { graphError, memoryLimit, mobileTrainingError, projectModelInfo } from '../ml/spec';
import { MetricsChart } from './MetricsChart';
import { NumberField } from './ModelBuilder';
import { AssetImage } from './media';
import { DevicePanel } from './DevicePanel';
import { AutoML } from './AutoML';

const ComputeBridge = lazy(() => import('./ComputeBridge'));

function smooth(values: Array<number | null>) {
  let last: number | null = null;
  return values.map(value => {
    if (value === null) return null;
    last = last === null ? value : 0.3 * value + 0.7 * last;
    return last;
  });
}

function metricValue(value: number | null | undefined, ratio = false) {
  return value === null || value === undefined ? '—' : ratio ? `${(value * 100).toFixed(1)}%` : value.toFixed(4);
}

function MetricTable({ metrics, scoreName, regression }: { metrics: Epoch[]; scoreName: string; regression: boolean }) {
  return <div className="table-wrap"><table><thead><tr>{['Epoch', 'Loss', 'Val loss', scoreName, `Val ${scoreName}`, 'Examples/s', 'Learning rate'].map(label => <th key={label} scope="col" title={definitions[label]}>{label}</th>)}</tr></thead>
    <tbody>{metrics.slice().reverse().map(metric => <tr key={metric.epoch}><td>{metric.epoch}</td><td>{metricValue(metric.loss)}</td><td>{metricValue(metric.valLoss)}</td><td>{metricValue(metric.score, !regression)}</td><td>{metricValue(metric.valScore, !regression)}</td><td>{metric.samplesPerSecond.toFixed(0)}</td><td>{metric.learningRate.toPrecision(3)}</td></tr>)}</tbody></table></div>;
}

function statusName(run: Run, active: boolean) {
  if (run.status === 'running' && !active) return 'Interrupted';
  return run.status[0].toUpperCase() + run.status.slice(1);
}

function SamplePredictions({ run, project }: { run: Run; project: Project }) {
  if (!run.predictions?.length) return null;
  const regression = isRegression(run.task);
  function tags(values: number[]) {
    if (regression) return values[0].toFixed(2);
    if (run.task === 'image-multilabel') return run.labels.filter((_label, index) => values[index] >= 0.5).map(label => label.name).join(', ') || 'None';
    const best = values.indexOf(Math.max(...values));
    return run.labels[best]?.name ?? 'Unknown';
  }
  return <section className="panel padding"><div className="section-title"><div><h2>Sample predictions</h2><p>Predictions from the latest completed epoch or the selected checkpoint.</p></div></div>
    <div className="sample-grid">{run.predictions.slice(0, 9).map(result => {
      const sample = project.samples.find(item => item.id === result.sampleId);
      return <article className="sample-card" key={result.sampleId}>
        {sample?.mime.startsWith('image/') && <div className="sample-media"><AssetImage hash={sample.hash} alt={result.name} /></div>}
        <div className="sample-copy"><strong>{tags(result.values)}</strong><small>Actual: {tags(result.actual)}</small></div>
      </article>;
    })}</div>
  </section>;
}

const presets = {
  Speed: { epochs: 6, batchSize: 16, learningRate: 0.005, patience: 3 },
  Balanced: { epochs: 12, batchSize: 16, learningRate: 0.003, patience: 4 },
  Accuracy: { epochs: 30, batchSize: 12, learningRate: 0.001, patience: 6 },
};

export default function TrainStudio({ project, update, log, training, next, data }: { project: Project; update: UpdateProject; log: Log; training: TrainingSession; next: () => void; data: () => void }) {
  const [bridge, setBridge] = useState(false);
  const [selection, setSelection] = useState('');
  const [smoothing, setSmoothing] = useState(false);
  const [chart, setChart] = useState<'loss' | 'score' | 'rate'>('loss');
  const active = training.context?.projectId === project.id ? training.context : undefined;
  const search = training.search?.projectId === project.id ? training.search : undefined;
  const run = project.runs.find(item => item.id === (active?.runId ?? selection)) ?? project.runs[0];
  const metrics = run?.metrics ?? [];
  const latest = metrics.at(-1);
  const config = project.config;
  const health = datasetHealth(project);
  const estimate = projectModelInfo(project);
  const mobileBlocked = training.mobile ? mobileTrainingError(project) : undefined;
  const smallerBatch = !active && !search && config.batchSize > 1 &&
    (estimate.memory > memoryLimit || /out of memory|training budget|memory budget|allocation failed|array buffer allocation/i.test(run?.error ?? ''));
  const blocked = mobileBlocked ?? graphError(project.graph) ?? (health.split.train < 2 ? (isDetection(project.task) ? 'Review at least two training images and draw a box for each class.' : 'Add at least two labeled training examples.') : estimate.error) ??
    (estimate.memory > memoryLimit ? 'Reduce the batch size or model width to fit the training budget.' : undefined);
  const spatial = isDetection(project.task) || isSegmentation(project.task) || isPose(project.task);
  const regression = isRegression(run?.task ?? project.task);
  const score = regression ? 'MAE' : 'Accuracy';
  const adjust = smoothing ? smooth : (values: Array<number | null>) => values;
  const series = chart === 'loss' ? [
    { label: 'Training loss', color: '--accent', values: adjust(metrics.map(item => item.loss)) },
    { label: 'Validation loss', color: '--blue', values: adjust(metrics.map(item => item.valLoss)) },
  ] : chart === 'score' ? [
    { label: `Training ${score}`, color: '--accent', values: adjust(metrics.map(item => item.score)) },
    { label: `Validation ${score}`, color: '--blue', values: adjust(metrics.map(item => item.valScore)) },
  ] : [{ label: 'Learning rate', color: '--purple', values: metrics.map(item => item.learningRate) }];
  const runningElsewhere = Boolean((training.context && !active) || (training.search && !search));
  const recoverable = run && !training.context && !training.search && ['running', 'paused', 'failed', 'stopped'].includes(run.status) && (run.checkpoint ?? 0) < run.config.epochs;
  const resumeBlocked = recoverable && training.mobile ? mobileTrainingError({ ...project, model: run.model, config: run.config }, run.preprocess) : undefined;
  const forkBlocked = run && training.mobile ? mobileTrainingError({ ...project, model: run.model }, run.preprocess) : undefined;
  const remaining = active && run && latest ? ((1 - training.fraction) * run.config.epochs * latest.seconds) : undefined;

  function writeConfig(changes: Partial<TrainConfig>) {
    update(value => ({ ...value, config: { ...value.config, ...changes } }));
  }
  function writeRun(changes: Partial<Run>) {
    if (run) update(value => ({ ...value, runs: value.runs.map(item => item.id === run.id ? { ...item, ...changes } : item) }), false);
  }

  return <div className="studio-grid">
    <div className="flow-stack">
      <section className="panel padding">
        <div className="section-title"><div><h2>Run control</h2><p>{active ? training.message : run ? statusName(run, false) : 'Start a run to see live metrics.'}</p></div><span className="tile-icon"><Activity size={20} /></span></div>
        <div className="row-actions">
          {!search && (active ? <>
            {active.status === 'paused' ? <button className="button primary" onClick={() => training.control('resume')}><Play size={16} /> Resume</button> :
              <button className="button" disabled={active.status !== 'running'} onClick={() => training.control('pause')}><Pause size={16} /> Pause</button>}
            <button className="button danger" disabled={active.status === 'stopping'} onClick={() => training.control('stop')}><Square size={15} /> {active.status === 'stopping' ? 'Stopping…' : 'Stop and keep best'}</button>
          </> : <>
            <button className="button primary" disabled={Boolean(blocked) || runningElsewhere} onClick={() => { setSelection(''); void training.start(project); }}><Play size={16} /> Train model</button>
            {recoverable && <button className="button" disabled={Boolean(resumeBlocked)} onClick={() => { void training.start(project, { resume: run }); }}>{run.checkpoint ? `Resume from epoch ${run.checkpoint}` : 'Restart interrupted run'}</button>}
          </>)}
          {!active && !search && <button className="button" onClick={() => setBridge(true)}><Cloud size={16} /> Compute Bridge</button>}
          {run?.checkpoint && <button className="button" onClick={next}>Evaluate checkpoint <ArrowRight size={15} /></button>}
        </div>
        {active && <><progress className="training-progress" value={training.fraction} max={1} aria-label="Training progress" /><div className="status-meta" role="status">{training.message}{remaining !== undefined && <span><Timer size={14} /> {remaining.toFixed(0)} s estimated left</span>}</div></>}
        {runningElsewhere && <p className="muted top-gap">A model is training in another project.</p>}
        {blocked && !active && <p className="negative top-gap" role="status">{blocked} {!mobileBlocked && health.split.train < 2 && <button className="text-button" onClick={data}>Open Data <ArrowRight size={14} /></button>}</p>}
        {resumeBlocked && resumeBlocked !== blocked && <p className="negative top-gap" role="status">{resumeBlocked}</p>}
        {run?.error && <p className="negative top-gap">{run.error}</p>}
        {smallerBatch && <button className="button small top-gap" onClick={() => writeConfig({ batchSize: Math.floor(config.batchSize / 2) })}>
          Set batch size to {Math.floor(config.batchSize / 2)}
        </button>}
      </section>
      {!spatial && <AutoML project={project} training={training} update={update} blocked={training.mobile ? mobileSearchError : blocked ?? (!health.split.val ? 'Add labeled validation examples to rank trials.' : undefined)} />}
      <div className="stat-tiles">
        {[
          { name: 'Epoch', value: run ? `${latest?.epoch ?? 0}/${run.config.epochs}` : '—' },
          { name: 'Training loss', value: metricValue(latest?.loss) },
          spatial ? { name: 'Validation loss', value: metricValue(latest?.valLoss) } : { name: `Validation ${score}`, value: metricValue(latest?.valScore, !regression) },
          { name: 'Examples / sec', value: latest?.samplesPerSecond.toFixed(1) ?? '—' },
        ].map(item => <div className="panel stat-tile" key={item.name}><small>{item.name}</small><strong>{item.value}</strong></div>)}
      </div>
      <section className="panel padding">
        <div className="section-title"><div><h2>Learning curves</h2><p>Training and validation metrics by epoch.</p></div>
          <div className="row-actions">{(['loss', 'score', 'rate'] as const).filter(item => !spatial || item !== 'score').map(item => <button key={item} className={`button small ${chart === item ? 'primary' : ''}`} aria-pressed={chart === item} onClick={() => setChart(item)}>{item === 'loss' ? 'Loss' : item === 'score' ? score : 'Rate'}</button>)}</div></div>
        {latest ? <>
          <MetricsChart series={series} label={`${chart === 'score' ? score : chart} by epoch`} floor={0} ceiling={chart === 'score' && !regression ? 1 : undefined} />
          <label className="checkline muted"><input type="checkbox" checked={smoothing} disabled={chart === 'rate'} onChange={event => setSmoothing(event.target.checked)} /> Smooth curves</label>
          <details className="top-gap"><summary>View epoch measurements</summary><MetricTable metrics={metrics} scoreName={score} regression={regression} /></details>
          {metrics.length >= 3 && latest.valLoss !== null && metrics.at(-3)?.valLoss !== null && latest.valLoss > (metrics.at(-3)?.valLoss ?? Infinity) * 1.12 &&
            latest.loss < (metrics.at(-3)?.loss ?? 0) && <p className="notice top-gap">Validation loss is rising while training loss falls. Additional examples, dropout or augmentation may improve generalization.</p>}
        </> : <Empty icon={<Gauge size={24} />} title="No training metrics yet" description="Loss and validation metrics appear here after the first epoch." />}
      </section>
      {run && !spatial && <SamplePredictions run={run} project={project} />}
    </div>
    <aside className="flow-stack">
      <DevicePanel project={project} mobile={training.mobile} run={run} busy={Boolean(training.context || training.search)}
        stats={training.tensors && training.tensors.runId === run?.id ? training.tensors.value : undefined} apply={writeConfig} />
      <section className="panel padding form-stack">
        <div className="section-title"><div><h2>Training settings</h2><p>Changes apply to the next run.</p></div><Cpu size={17} /></div>
        <div className="row-actions">{Object.entries(presets).map(([name, values]) => <button key={name} className="button small" title={`${values.epochs} epochs, batch ${values.batchSize}, learning rate ${values.learningRate}`} onClick={() => writeConfig(values)}>{name}</button>)}</div>
        <div className="field-grid">
          <NumberField label="Epochs" value={config.epochs} min={1} max={200} update={epochs => writeConfig({ epochs })} title="How many passes to make over the dataset." />
          <NumberField label="Batch size" value={config.batchSize} min={1} max={128} update={batchSize => writeConfig({ batchSize })} title="Examples processed per optimizer step." />
        </div>
        <NumberField label="Learning rate" value={config.learningRate} min={0.000001} max={1} step={0.000001} update={learningRate => writeConfig({ learningRate })} title="How far the optimizer moves the weights on each step." />
        <label>Optimizer<select value={config.optimizer} onChange={event => writeConfig({ optimizer: event.target.value as TrainConfig['optimizer'] })}>
          <option value="adam">Adam</option><option value="sgd">SGD</option><option value="rmsprop">RMSProp</option>
        </select></label>
        <details><summary>Advanced settings</summary><div className="form-stack top-gap">
          <label>Backend<select value={config.backend} onChange={event => writeConfig({ backend: event.target.value as TrainConfig['backend'] })}><option value="auto">Automatic (WebGL → CPU)</option><option value="webgl">Prefer WebGL</option><option value="cpu">CPU</option></select></label>
          <label>Learning rate schedule<select value={config.schedule} onChange={event => writeConfig({ schedule: event.target.value as TrainConfig['schedule'] })}><option value="constant">Constant</option><option value="cosine">Cosine decay</option><option value="step">Step decay</option></select></label>
          {isRegression(project.task) && <label>Loss<select value={config.loss} onChange={event => writeConfig({ loss: event.target.value as TrainConfig['loss'] })}><option value="default">Mean squared error</option><option value="mae">Mean absolute error</option></select></label>}
          <NumberField label="Early stopping patience (0 to disable)" value={config.patience} min={0} max={200} update={patience => writeConfig({ patience })} />
          <NumberField label="Time limit in minutes (0 to disable)" value={config.timeBudget} min={0} max={180} update={timeBudget => writeConfig({ timeBudget })} />
          {project.assignment ? <label>Seed<input type="number" value={project.assignment.seed} readOnly /></label> :
            <NumberField label="Seed" value={config.seed} min={0} max={2147483600} update={seed => writeConfig({ seed })} />}
          {([{ key: 'shuffle', label: 'Shuffle between epochs' }, { key: 'balance', label: 'Oversample underrepresented classes' }, { key: 'pauseHidden', label: 'Pause when tab is hidden' }] as const).map(({ key, label }) =>
            <label className="checkline" key={key}><input type="checkbox" checked={config[key]} onChange={event => writeConfig({ [key]: event.target.checked })} />{label}</label>)}
        </div></details>
        <small>{formatBytes(estimate.memory)} estimated model and batch memory{active && training.backend ? ` · ${training.backend.toUpperCase()} active` : ''}</small>
      </section>
      <section className="panel padding form-stack">
        <h2>Run history</h2>
        {!project.runs.length ? <p className="muted">Your checkpoints appear here after training.</p> : <>
          <label>Selected run<select value={run?.id ?? ''} onChange={event => setSelection(event.target.value)} disabled={Boolean(active)}>
            {project.runs.map(item => <option value={item.id} key={item.id}>{item.name} · {statusName(item, active?.runId === item.id)}</option>)}
          </select></label>
          {run && <>
            <label>Run name<input defaultValue={run.name} key={`${run.id}:name:${run.name}`} maxLength={80} onBlur={event => { const name = event.target.value.trim(); if (name) writeRun({ name }); else event.target.value = run.name; }} /></label>
            <label>Notes<textarea rows={2} key={`${run.id}:notes`} defaultValue={run.notes} maxLength={500} onBlur={event => writeRun({ notes: event.target.value })} /></label>
            <small>{run.bestEpoch ? `Best checkpoint at epoch ${run.bestEpoch} · ` : ''}{run.backend?.toUpperCase() ?? 'No backend recorded'}</small>
            {run.forkedFrom && <small>Forked from {run.forkedFrom.name}, epoch {run.forkedFrom.epoch}.</small>}
            {run.checkpoint && run.preprocess && <>
              <button className="button" disabled={Boolean(training.context || training.search || forkBlocked)} onClick={() => {
                setSelection('');
                void training.start(project, { fork: run });
              }}><GitFork size={16} /> Fork best checkpoint</button>
              <small>{forkBlocked ?? 'Uses the checkpoint model and preprocessing with the current training settings.'}</small>
            </>}
          </>}
        </>}
      </section>
    </aside>
    {bridge && <Suspense fallback={<p role="status">Opening Compute Bridge…</p>}><ComputeBridge project={project} update={update} log={log} close={() => { setBridge(false); setSelection(''); }} /></Suspense>}
  </div>;
}
