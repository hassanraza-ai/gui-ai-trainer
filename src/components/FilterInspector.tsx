import { useState } from 'react';
import { errorMessage, type Run } from '../domain';
import { getRunCheckpoint } from '../ml/session';
import type { checkpointWeights } from '../ml/onnx';

type Kernel = ReturnType<typeof checkpointWeights>[number];

export default function FilterInspector({ run }: { run: Run }) {
  const layers = run.model.layers.filter(layer => !layer.disabled && (layer.type === 'conv' || layer.type === 'depthwise'));
  const [kernels, setKernels] = useState<Array<{ name: string; tensor: Kernel }>>();
  const [layerIndex, setLayerIndex] = useState(0);
  const [inputChannel, setInputChannel] = useState(0);
  const [filter, setFilter] = useState(0);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState('');
  const tensor = kernels?.[layerIndex]?.tensor;
  const [height, width, channels, filters] = tensor?.shape ?? [0, 0, 0, 0];
  const values = tensor ? Array.from({ length: height }, (_, row) => Array.from({ length: width }, (_, col) =>
    tensor.values[(((row * width + col) * channels + inputChannel) * filters) + filter],
  )) : [];
  const maximum = Math.max(0.000001, ...values.flat().map(Math.abs));

  async function load() {
    setBusy(true);
    setFailure('');
    try {
      const [{ checkpointWeights }, checkpoint] = await Promise.all([import('../ml/onnx'), getRunCheckpoint(run)]);
      const weights = checkpointWeights(checkpoint);
      const loaded = [];
      for (const [index, layer] of layers.entries()) {
        const name = `layer_${layer.id.replace(/[^a-z0-9]/gi, '_')}/${layer.type === 'depthwise' ? 'depthwise_kernel' : 'kernel'}`;
        const tensor = weights.find(item => item.shape.length === 4 && (item.name === name || item.name.startsWith(name + '_')));
        if (tensor) loaded.push({ name: `${layer.type === 'depthwise' ? 'Depthwise convolution' : 'Convolution'} ${index + 1}`, tensor });
      }
      if (!loaded.length) throw new Error('This checkpoint has no readable convolution weights.');
      setKernels(loaded);
    } catch (error) { setFailure(errorMessage(error)); }
    finally { setBusy(false); }
  }

  return <section className="panel padding form-stack" aria-label="Convolution filters">
    <div><h2>Convolution filters</h2><p className="muted">Inspect one input channel of a learned kernel from this checkpoint.</p></div>
    {!kernels && <button className="button small" disabled={busy} onClick={() => { void load(); }}>Show learned filters</button>}
    {busy && <p role="status">Reading checkpoint weights…</p>}
    {failure && <p role="alert" className="negative">{failure}</p>}
    {tensor && kernels && <>
      <div className="field-grid">
        <label className="field">Convolution layer<select value={layerIndex} onChange={event => {
          setLayerIndex(Number(event.target.value));
          setInputChannel(0);
          setFilter(0);
        }}>{kernels.map((layer, index) => <option key={layer.name} value={index}>{layer.name}</option>)}</select></label>
        <label className="field">Input channel<select value={inputChannel} onChange={event => setInputChannel(Number(event.target.value))}>
          {Array.from({ length: channels }, (_, index) => <option key={index} value={index}>{index + 1}</option>)}
        </select></label>
        <label className="field">Filter<select value={filter} onChange={event => setFilter(Number(event.target.value))}>
          {Array.from({ length: filters }, (_, index) => <option key={index} value={index}>{index + 1}</option>)}
        </select></label>
      </div>
      <div className="table-wrap"><table className="kernel-table" aria-label="Learned kernel weights">
        <tbody>{values.map((row, rowIndex) => <tr key={rowIndex}>{row.map((value, columnIndex) =>
          <td key={columnIndex} style={{ backgroundColor: `color-mix(in srgb, ${value < 0 ? 'var(--red)' : 'var(--green)'} ${Math.min(26, 26 * Math.abs(value) / maximum)}%, var(--panel))` }}>
            {value.toFixed(3)}
          </td>,
        )}</tr>)}</tbody>
      </table></div>
    </>}
  </section>;
}
