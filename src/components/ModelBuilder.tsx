import { ModelLayerStack, NumberField } from './ModelLayerStack';
import { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import { ArrowRight, Boxes, Code2, Cpu, Database, Network, TrainFront } from 'lucide-react';
import { type UpdateProject } from '../App';
import { formatBytes, isAudio, isDetection, isImage, isRegression, isSegmentation, isPose, isText, outputSize, type Preprocess, type Project } from '../domain';
import { imageModels, makePresetModel, tableModels } from '../data/templates';
import { backbones, backboneNames } from '../ml/backbones';
import { readRow } from '../data/dataset';
import { fitTable } from '../ml/preprocess';
import { graphError, headActivation, inputShape, layerNames, memoryLimit, projectModelInfo } from '../ml/spec';

const Pipeline = lazy(() => import('./Pipeline'));
const shapes = (values: number[]) => values.join(' × ');

export { NumberField } from './ModelLayerStack';

export default function ModelBuilder({ project, update, navigate }: { project: Project; update: UpdateProject; navigate: (mode: 'data' | 'train') => void }) {
  const [view, setView] = useState<'stack' | 'graph' | 'spec'>('stack');
  const [stackVersion, setStackVersion] = useState(0);
  const [prep, setPrep] = useState<{ projectId: string; value: Preprocess }>();
  const [featureError, setFeatureError] = useState('');
  const image = isImage(project.task);
  const text = isText(project.task);
  const detection = isDetection(project.task);
  const segmentation = isSegmentation(project.task);
  const pose = isPose(project.task);
  const tableUses = useMemo(() => project.samples.filter(item => !item.excluded && item.split === 'train'), [project.samples]);
  const { columns, target } = project;
  useEffect(() => {
    if (image || text || isAudio(project.task) || !columns.length) return;
    let alive = true;
    async function fit() {
      const rows = [];
      for (const sample of tableUses) {
        if (!alive) return;
        rows.push(await readRow(sample.hash));
      }
      const value = fitTable(project, rows);
      if (alive) { setPrep({ projectId: project.id, value }); setFeatureError(''); }
    }
    void fit().catch(error => { if (alive) { setPrep(undefined); setFeatureError(error.message); } });
    return () => { alive = false; };
    // Table preprocessing depends on the target, column definitions, task and training rows.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [image, text, columns, target, tableUses, project.id, project.task]);
  const shape = inputShape(project, prep?.projectId === project.id ? prep.value : undefined);
  const info = projectModelInfo(project, prep?.projectId === project.id ? prep.value : undefined);
  const backbone = project.model.backbone && backbones[project.model.backbone];
  const outputs = outputSize(project.task, project.labels);
  const profiles = pose ? [{ id: 'pose', name: 'MobileNetV3 pose head', description: 'Frozen spatial features with a trainable landmark coordinate head' }] : segmentation ? [{ id: 'segmentation', name: 'MobileNetV3 mask decoder', description: 'A trainable mask decoder on two frozen MobileNetV3 feature scales' }] : detection ? [{ id: 'detector', name: 'MobileNetV3 spatial detector', description: 'Frozen spatial MobileNetV3 features with a trainable detection head' }] : image ? imageModels : text ? [{ id: 'text', name: 'MiniLM classifier head', description: 'Frozen MiniLM sentence embeddings with an editable classifier head' }] :
    isAudio(project.task) ? [{ id: 'audio', name: 'Spectrogram CNN', description: 'A 32 × 64 log-mel spectrogram from a 1-second mono clip' }] : tableModels;
  const costs = info.steps.map((step, i) => ({ ...step, title: `${i + 1} · ${layerNames[step.layer.type]}${step.layer.disabled ? ' (off)' : ''}` }));
  const largest = costs.filter(s => s.activationBytes).sort((a, b) => b.activationBytes! - a.activationBytes!)[0];
  const estimated = Math.min(100, 100 * info.memory / memoryLimit);
  const pipelineProblem = graphError(project.graph);
  return <div className="studio-grid">
    <div className="flow-stack">
      <div className="builder-journey">
        <button onClick={() => navigate('data')}><Database size={16} /><span>Dataset<small>{project.samples.length} examples</small></span><ArrowRight size={14} /></button>
        <div className="journey-current"><Boxes size={17} /><span>Model<small>{project.model.name}</small></span><ArrowRight size={14} /></div>
        <button onClick={() => navigate('train')}><TrainFront size={17} /><span>Training<small>{project.config.epochs} epochs</small></span></button>
      </div>
      <div className="row-actions" aria-label="Model design view">
        <button className={`button small ${view === 'stack' ? 'primary' : ''}`} aria-pressed={view === 'stack'} onClick={() => setView('stack')}><Boxes size={15} /> Layer stack</button>
        <button className={`button small ${view === 'graph' ? 'primary' : ''}`} aria-pressed={view === 'graph'} onClick={() => setView('graph')}><Network size={15} /> Pipeline graph</button>
        <button className={`button small ${view === 'spec' ? 'primary' : ''}`} aria-pressed={view === 'spec'} onClick={() => setView('spec')}><Code2 size={15} /> Model spec</button>
      </div>
      {view === 'graph' && <Suspense fallback={<p role="status">Opening graph…</p>}><Pipeline project={project} update={update} /></Suspense>}
      {view === 'spec' && <section className="panel padding"><h2>Model specification</h2><pre className="code-panel">{JSON.stringify({ input: shape, ...project.model, head: { outputs, activation: headActivation(project) } }, null, 2)}</pre></section>}
      {view === 'stack' && <section className="panel padding">
        <div className="section-title"><div><h2>{project.model.name}</h2><p>{backbone ? 'Edit the layers that train on extracted image features.' : 'Layers run from input to output.'}</p></div><span className="tile-icon"><Boxes size={19} /></span></div>
        <div className="layer-terminal"><strong>{detection || segmentation || pose ? 'Frozen MobileNetV3 feature map' : text ? 'Frozen MiniLM output' : backbone ? 'Frozen backbone output' : 'Input'}</strong><code>{shapes(shape)}</code></div>
        <ModelLayerStack key={stackVersion} model={project.model} input={shape} steps={info.steps}
          onLayers={layers => update(value => ({ ...value, model: { ...value.model, layers } }))} />
        <div className="layer-terminal"><strong>Prediction head</strong><code>{pose ? `${project.labels.length} landmarks · ${outputs} coordinates` : segmentation ? `28 × 28 mask · ${outputs + 1} classes` : detection ? `7 × 7 grid · ${outputs} classes` : isRegression(project.task) ? '1 numeric output' : `${outputs} ${headActivation(project)} outputs`}</code></div>
      </section>}
    </div>
    <aside className="flow-stack">
      <section className="panel padding">
        <div className="section-title"><h2>Inspector</h2><Cpu size={17} /></div>
        <dl className="shortcuts">
          <div><dt>Input shape</dt><dd className="mono">{shapes(shape)}</dd></div>
          {backbone && <div><dt>Frozen parameters</dt><dd className="mono">{backbone.parameters.toLocaleString()}</dd></div>}
          <div><dt>{backbone ? 'Head parameters' : 'Parameters'}</dt><dd className="mono">{info.params.toLocaleString()}</dd></div>
          <div><dt>{backbone ? 'Head operations / example' : 'Operations / example'}</dt><dd className="mono">{info.operations.toLocaleString()}</dd></div>
          <div><dt>Training memory estimate</dt><dd className="mono">{formatBytes(info.memory)}</dd></div>
        </dl>
        <div className="meter top-gap" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(estimated)} aria-label="Estimated training budget used"><span style={{ width: `${estimated}%`, minWidth: 3, background: estimated >= 100 ? 'var(--red)' : estimated >= 80 ? 'var(--accent)' : 'var(--green)' }} /></div>
        <small>Model and batch estimate, before backend overhead and input cache.</small>
        <details className="top-gap"><summary>Layer costs</summary>
          <div className="form-stack top-gap">
            <small>Operations per example and float32 output memory per batch. Shared buffers and backend overhead can change actual use.</small>
            {estimated >= 80 && <p className="notice">Near the training budget. Lower the batch size or reduce layer widths before training.</p>}
            {largest && <small>Largest editable layer output · {largest.title} · {formatBytes(largest.activationBytes!)}</small>}
            {[...costs, ...(!info.error ? [{ ...info.outputHead, title: 'Output head', error: undefined }] : [])].map(step =>
              <div key={step.title} className="notice">
                <strong>{step.title}</strong>
                <p className="mono">{shapes(step.input)} → {step.output ? shapes(step.output) : '—'}</p>
                {step.error ? <small className="negative">{step.error}</small> : step.params !== undefined &&
                  <small>{step.params.toLocaleString()} parameters · {step.operations?.toLocaleString()} ops · {formatBytes(step.activationBytes ?? 0)}</small>}
              </div>)}
          </div>
        </details>
        {(info.error || featureError || pipelineProblem) && <p className="negative top-gap" role="status">{info.error || featureError || pipelineProblem}</p>}
        <button className="button primary top-gap" onClick={() => navigate('train')}>Training settings <ArrowRight size={16} /></button>
      </section>
      <section className="panel padding form-stack">
        <h2>Model preset</h2>
        <label>Architecture<select value={profiles.find(profile => profile.name === project.model.name)?.id ?? ''} onChange={event => {
          const preset = event.target.value;
          update(value => ({ ...value, model: makePresetModel(value.task, preset) })); setStackVersion(value => value + 1);
        }}><option value="" disabled>Custom layers</option>{profiles.map(profile => <option value={profile.id} key={profile.id}>{profile.name}</option>)}</select></label>
        <small>{profiles.find(profile => profile.name === project.model.name)?.description}</small>
        <details><summary>Replace current layers with the selected preset</summary><div className="top-gap">
          <button className="button small" onClick={() => {
            const preset = profiles.find(profile => profile.name === project.model.name)?.id ?? profiles[0].id;
            update(value => ({ ...value, model: makePresetModel(value.task, preset) })); setStackVersion(value => value + 1);
          }}>Reset selected preset</button>
        </div></details>
        {backbone && project.model.backbone && <div className="notice"><p>{backboneNames[project.model.backbone]} uses {backbone.size} × {backbone.size} images and downloads {formatBytes(backbone.bytes)} of pretrained weights on first use.</p><small><a href={backbone.source} target="_blank" rel="noreferrer">ImageNet weights · Apache-2.0</a></small></div>}
        {image && !backbone && !detection && !segmentation && !pose && <NumberField label="Square input (px)" value={project.model.imageSize} min={16} max={160} update={imageSize => update(value => ({ ...value, model: { ...value.model, imageSize } }))} />}
      </section>
      <details className="panel padding"><summary>Project details</summary><div className="form-stack top-gap">
        <label>Project name<input defaultValue={project.name} key={project.name} maxLength={80} onBlur={event => {
          const name = event.target.value.trim();
          if (name && name !== project.name) update(value => ({ ...value, name }));
          else event.target.value = project.name;
        }} /></label><label>Description<textarea defaultValue={project.description} key={project.description} rows={3} maxLength={500} onBlur={event => {
          const description = event.target.value;
          if (description !== project.description) update(value => ({ ...value, description }));
        }} /></label>
      </div></details>
    </aside>
  </div>;
}
