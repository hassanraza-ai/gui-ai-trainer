import { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import { ArrowDown, ArrowRight, ArrowUp, Boxes, Code2, Copy, Cpu, Database, Network, Plus, TrainFront, Trash2 } from 'lucide-react';
import { type UpdateProject } from '../App';
import { formatBytes, isAudio, isDetection, isImage, isRegression, isSegmentation, isPose, isText, outputSize, uid, type Activation, type Layer, type Preprocess, type Project } from '../domain';
import { imageModels, makePresetModel, tableModels } from '../data/templates';
import { backbones, backboneNames } from '../ml/backbones';
import { readRow } from '../data/dataset';
import { fitTable } from '../ml/preprocess';
import { graphError, headActivation, inputShape, layerNames, memoryLimit, projectModelInfo } from '../ml/spec';

const Pipeline = lazy(() => import('./Pipeline'));
const activations: Activation[] = ['linear', 'relu', 'sigmoid', 'tanh', 'softmax'];
const shapes = (values: number[]) => values.join(' × ');
const layerTypes = Object.keys(layerNames) as Layer['type'][];

export function NumberField({ label, value, update, min, max, step = 1, title }: { label: string; value: number; update: (value: number) => void; min: number; max: number; step?: number; title?: string }) {
  return <label className="field" title={title}>{label}<input type="number" min={min} max={max} step={step} defaultValue={value} key={value} onBlur={event => {
    if (!event.target.validity.valid || event.target.value === '' || !Number.isFinite(event.target.valueAsNumber)) { event.target.value = String(value); return; }
    const next = event.target.valueAsNumber;
    if (next !== value) update(next);
  }} onKeyDown={event => { if (event.key === 'Enter') { event.preventDefault(); event.currentTarget.blur(); } }} /></label>;
}

function newLayer(type: Layer['type'], current: number[]): Layer {
  const id = uid();
  switch (type) {
    case 'dense': return { id, type, units: 24, activation: 'relu' };
    case 'conv': case 'depthwise': return { id, type, filters: type === 'conv' ? 12 : 1, kernel: 3, stride: 1, activation: 'relu' };
    case 'maxpool': case 'avgpool': return { id, type, size: 2 };
    case 'dropout': return { id, type, rate: 0.15 };
    case 'activation': return { id, type, activation: 'relu' };
    case 'reshape': return { id, type, shape: current };
    default: return { id, type };
  }
}

function LayerFields({ layer, apply }: { layer: Layer; apply: (layer: Layer) => void }) {
  return <div className="field-grid">
    {'units' in layer && <NumberField label="Units" value={layer.units} min={1} max={1024} update={units => apply({ ...layer, units })} />}
    {'filters' in layer && <>
      <NumberField label={layer.type === 'depthwise' ? 'Depth multiplier' : 'Filters'} value={layer.filters} min={1} max={layer.type === 'depthwise' ? 8 : 256} update={filters => apply({ ...layer, filters })} />
      <NumberField label="Kernel" value={layer.kernel} min={1} max={9} update={kernel => apply({ ...layer, kernel })} />
      <NumberField label="Stride" value={layer.stride} min={1} max={4} update={stride => apply({ ...layer, stride })} />
    </>}
    {'activation' in layer && <label className="field">Activation<select value={layer.activation} onChange={event => apply({ ...layer, activation: event.target.value as Activation })}>{activations.map(item => <option key={item} value={item}>{item}</option>)}</select></label>}
    {'size' in layer && <NumberField label="Pool size" value={layer.size} min={2} max={8} update={size => apply({ ...layer, size })} />}
    {'rate' in layer && <NumberField label="Dropout rate" value={layer.rate} min={0} max={0.95} step={0.01} update={rate => apply({ ...layer, rate })} />}
    {'shape' in layer && <label className="field">Target shape<input defaultValue={layer.shape.join(', ')} key={layer.shape.join(',')} onBlur={event => {
      const shape = event.target.value.split(',').map(side => Number(side.trim()));
      if (shape.length <= 3 && shape.every(side => Number.isInteger(side) && side > 0 && side <= 65_536)) apply({ ...layer, shape });
      else event.target.value = layer.shape.join(', ');
    }} /></label>}
  </div>;
}

export default function ModelBuilder({ project, update, navigate }: { project: Project; update: UpdateProject; navigate: (mode: 'data' | 'train') => void }) {
  const [view, setView] = useState<'stack' | 'graph' | 'spec'>('stack');
  const [active, setActive] = useState('');
  const [toAdd, setToAdd] = useState<Layer['type']>('dense');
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
  const activeLayer = project.model.layers.find(layer => layer.id === active);
  const estimated = Math.min(100, 100 * info.memory / memoryLimit);
  const pipelineProblem = graphError(project.graph);
  function editLayers(layers: Layer[]) { update(value => ({ ...value, model: { ...value.model, layers } })); }
  function changeLayer(layer: Layer) { editLayers(project.model.layers.map(item => item.id === layer.id ? layer : item)); }
  function move(index: number, amount: number) {
    const layers = [...project.model.layers];
    [layers[index], layers[index + amount]] = [layers[index + amount], layers[index]];
    editLayers(layers);
  }
  function duplicate(index: number) {
    const layer = { ...structuredClone(project.model.layers[index]), id: uid() };
    editLayers(project.model.layers.toSpliced(index + 1, 0, layer));
    setActive(layer.id);
  }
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
        <ol className="layer-list">
          {info.steps.map(({ layer, output, params, error }, index) => <li key={layer.id} className={layer.id === active ? 'layer-item active' : 'layer-item'}>
            <div className="layer-row">
              <button className="layer-select" onClick={() => setActive(current => current === layer.id ? '' : layer.id)} aria-expanded={layer.id === active}>
                <strong>{layerNames[layer.type]}</strong>{layer.disabled && <small>Disabled</small>}<code>{output ? shapes(output) : '—'}{params ? ` · ${params.toLocaleString()} params` : ''}</code>
              </button>
              <button className="icon-button" disabled={index === 0} onClick={() => move(index, -1)} aria-label={`Move layer ${index + 1} up`}><ArrowUp size={14} /></button>
              <button className="icon-button" disabled={index === info.steps.length - 1} onClick={() => move(index, 1)} aria-label={`Move layer ${index + 1} down`}><ArrowDown size={14} /></button>
            </div>
            {error && <p className="negative layer-fields">{error}</p>}
            {layer.id === active && <div className="layer-fields"><LayerFields layer={layer} apply={changeLayer} /><div className="row-actions top-gap">
              <label className="checkline"><input type="checkbox" checked={!layer.disabled} onChange={event => changeLayer({ ...layer, disabled: !event.target.checked })} /> Enabled</label>
              <button className="button small" onClick={() => duplicate(index)}><Copy size={14} /> Duplicate</button>
              <button className="button small danger" onClick={() => { editLayers(project.model.layers.filter(item => item.id !== layer.id)); setActive(''); }}><Trash2 size={14} /> Remove</button>
            </div></div>}
          </li>)}
        </ol>
        <div className="inline-form layer-add">
          <select aria-label="Layer type" value={toAdd} onChange={event => setToAdd(event.target.value as Layer['type'])}>{layerTypes.map(type => <option value={type} key={type}>{layerNames[type]}</option>)}</select>
          <button className="button" disabled={project.model.layers.length >= 32} onClick={() => {
            const index = activeLayer ? project.model.layers.indexOf(activeLayer) + 1 : project.model.layers.length;
            const layer = newLayer(toAdd, info.steps[index - 1]?.output ?? shape);
            editLayers(project.model.layers.toSpliced(index, 0, layer)); setActive(layer.id);
          }}><Plus size={16} /> Add layer</button>
        </div>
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
        {(info.error || featureError || pipelineProblem) && <p className="negative top-gap" role="status">{info.error || featureError || pipelineProblem}</p>}
        <button className="button primary top-gap" onClick={() => navigate('train')}>Training settings <ArrowRight size={16} /></button>
      </section>
      <section className="panel padding form-stack">
        <h2>Model preset</h2>
        <label>Architecture<select value={profiles.find(profile => profile.name === project.model.name)?.id ?? ''} onChange={event => {
          const preset = event.target.value;
          update(value => ({ ...value, model: makePresetModel(value.task, preset) })); setActive('');
        }}><option value="" disabled>Custom layers</option>{profiles.map(profile => <option value={profile.id} key={profile.id}>{profile.name}</option>)}</select></label>
        <small>{profiles.find(profile => profile.name === project.model.name)?.description}</small>
        <details><summary>Replace current layers with the selected preset</summary><div className="top-gap">
          <button className="button small" onClick={() => {
            const preset = profiles.find(profile => profile.name === project.model.name)?.id ?? profiles[0].id;
            update(value => ({ ...value, model: makePresetModel(value.task, preset) })); setActive('');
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
