import { useState } from 'react';
import type { Label, Point, PosePoint, Sample } from '../domain';
import { PoseOverlay } from './PoseOverlay';
import { AssetImage } from './media';

const clamp = (value: number) => Math.max(0, Math.min(1, value));

export function PoseEditor({ sample, labels, save, readOnly = false }: { sample: Sample; labels: Label[]; save: (points: PosePoint[]) => void; readOnly?: boolean }) {
  const [selected, setSelected] = useState('');
  const points = sample.keypoints ?? [];
  const label = labels.find(item => item.id === selected) ?? labels[0];
  const existing = points.find(point => point.labelId === label?.id);

  function place(point: Point) {
    if (readOnly || !label) return;
    save([...points.filter(item => item.labelId !== label.id), { labelId: label.id, ...point }]);
  }

  return <section className="form-stack" aria-label="Pose landmark editor">
    {!readOnly && <label>Landmark<select aria-label="Landmark" value={label?.id ?? ''} onChange={event => setSelected(event.target.value)}>
      {!labels.length && <option value="">Add a landmark in Data</option>}
      {labels.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
    </select></label>}
    <div className="box-frame pose-editor" role="group" aria-label="Landmark placement area" onClick={event => {
      const frame = event.currentTarget.getBoundingClientRect();
      if (frame.width && frame.height) place({ x: clamp((event.clientX - frame.left) / frame.width), y: clamp((event.clientY - frame.top) / frame.height) });
    }}>
      <AssetImage hash={sample.hash} alt={sample.name} />
      <PoseOverlay labels={labels} points={points} />
    </div>
    <small role="status">{points.length} of {labels.length} landmarks placed. Leave hidden landmarks unmarked.</small>
    {label && !readOnly && <form key={`${label.id}/${existing?.x}/${existing?.y}`} className="form-stack" onSubmit={event => {
      event.preventDefault();
      const data = new FormData(event.currentTarget);
      place({ x: clamp(Number(data.get('x')) / 100), y: clamp(Number(data.get('y')) / 100) });
    }}>
      <div className="field-grid">
        <label>X position (%)<input type="number" name="x" min="0" max="100" step="any" required defaultValue={existing ? Number((existing.x * 100).toFixed(2)) : ''} /></label>
        <label>Y position (%)<input type="number" name="y" min="0" max="100" step="any" required defaultValue={existing ? Number((existing.y * 100).toFixed(2)) : ''} /></label>
      </div>
      <div className="row-actions">
        <button className="button small">Set position</button>
        <button type="button" className="button small" disabled={!existing} onClick={() => save(points.filter(point => point.labelId !== label.id))}>Remove point</button>
      </div>
    </form>}
  </section>;
}
