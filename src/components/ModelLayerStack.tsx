import { useState } from 'react';
import { ArrowDown, ArrowUp, Copy, Plus, Trash2 } from 'lucide-react';
import { uid, type Activation, type Layer, type ModelSpec } from '../domain';
import { layerNames, type projectModelInfo } from '../ml/spec';

const activations: Activation[] = ['linear', 'relu', 'sigmoid', 'tanh', 'softmax'];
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

type LayerStep = ReturnType<typeof projectModelInfo>['steps'][number];

export function ModelLayerStack({ model, input, steps, onLayers }: {
  model: ModelSpec; input: number[]; steps?: LayerStep[]; onLayers?: (layers: Layer[]) => void;
}) {
  const [active, setActive] = useState('');
  const [toAdd, setToAdd] = useState<Layer['type']>('dense');
  const readOnly = !onLayers;
  const layers = model.layers.map((layer, index) => ({ layer, output: steps?.[index]?.output, params: steps?.[index]?.params, error: steps?.[index]?.error }));
  const activeLayer = model.layers.find(layer => layer.id === active);
  const shapes = (values: number[]) => values.join(' × ');
  const editLayers = (layers: Layer[]) => onLayers?.(layers);
  function changeLayer(layer: Layer) { editLayers(model.layers.map(item => item.id === layer.id ? layer : item)); }
  function move(index: number, amount: number) {
    const layers = [...model.layers];
    [layers[index], layers[index + amount]] = [layers[index + amount], layers[index]];
    editLayers(layers);
  }
  function duplicate(index: number) {
    const layer = { ...structuredClone(model.layers[index]), id: uid() };
    editLayers(model.layers.toSpliced(index + 1, 0, layer));
    setActive(layer.id);
  }
  return <>
    <ol className="layer-list">
      {layers.map(({ layer, output, params, error }, index) => <li key={layer.id} className={layer.id === active ? 'layer-item active' : 'layer-item'}>
        <div className="layer-row">
          <button className="layer-select" onClick={() => setActive(current => current === layer.id ? '' : layer.id)} aria-expanded={layer.id === active}>
            <strong>{layerNames[layer.type]}</strong>{layer.disabled && <small>Disabled</small>}{steps && <code>{output ? shapes(output) : '—'}{params ? ` · ${params.toLocaleString()} params` : ''}</code>}
          </button>
          {!readOnly && <>
          <button className="icon-button" disabled={index === 0} onClick={() => move(index, -1)} aria-label={`Move layer ${index + 1} up`}><ArrowUp size={14} /></button>
          <button className="icon-button" disabled={index === layers.length - 1} onClick={() => move(index, 1)} aria-label={`Move layer ${index + 1} down`}><ArrowDown size={14} /></button>
          </>}
        </div>
        {error && <p className="negative layer-fields">{error}</p>}
        {layer.id === active && <div className="layer-fields"><fieldset className="layer-fieldset" disabled={readOnly}><LayerFields layer={layer} apply={changeLayer} /></fieldset>{!readOnly && <div className="row-actions top-gap">
          <label className="checkline"><input type="checkbox" checked={!layer.disabled} onChange={event => changeLayer({ ...layer, disabled: !event.target.checked })} /> Enabled</label>
          <button className="button small" disabled={model.layers.length >= 32} onClick={() => duplicate(index)}><Copy size={14} /> Duplicate</button>
          <button className="button small danger" onClick={() => { editLayers(model.layers.filter(item => item.id !== layer.id)); setActive(''); }}><Trash2 size={14} /> Remove</button>
        </div>}</div>}
      </li>)}
    </ol>
    {!readOnly && <div className="inline-form layer-add">
      <select aria-label="Layer type" value={toAdd} onChange={event => setToAdd(event.target.value as Layer['type'])}>{layerTypes.map(type => <option value={type} key={type}>{layerNames[type]}</option>)}</select>
      <button className="button" disabled={model.layers.length >= 32} onClick={() => {
        const index = activeLayer ? model.layers.indexOf(activeLayer) + 1 : model.layers.length;
        const layer = newLayer(toAdd, steps?.[index - 1]?.output ?? input);
        editLayers(model.layers.toSpliced(index, 0, layer)); setActive(layer.id);
      }}><Plus size={16} /> Add layer</button>
    </div>}
  </>;
}
