import { useState } from 'react';
import { uid, type Label, type MaskRegion, type Point, type Sample } from '../domain';
import { AssetImage } from './media';

function coords(points: Point[]) {
  return points.map(point => `${1000 * point.x},${1000 * point.y}`).join(' ');
}

export function RegionEditor({ sample, labels, save, readOnly = false }: { sample: Sample; labels: Label[]; save: (value: MaskRegion[]) => void; readOnly?: boolean }) {
  const [labelId, setLabelId] = useState('');
  const [points, setPoints] = useState<Point[]>([]);
  const label = labels.find(item => item.id === labelId) ?? labels[0];
  const regions = sample.regions ?? [];

  function finish() {
    if (!label || points.length < 3 || regions.length >= 80) return;
    save([...regions, { id: uid(), labelId: label.id, points }]);
    setPoints([]);
  }

  return <section className="form-stack" aria-label="Segmentation mask editor">
    {!readOnly && <label>Region class<select value={label?.id ?? ''} onChange={event => setLabelId(event.target.value)}>
      {!labels.length && <option value="">Add a class in Data</option>}
      {labels.map(item => <option value={item.id} key={item.id}>{item.name}</option>)}
    </select></label>}
    <div className="box-frame mask-editor" role="group" aria-label="Polygon drawing area" tabIndex={0}
      onKeyDown={event => {
        if (event.key === 'Enter' && points.length >= 3) { event.preventDefault(); finish(); }
        if (event.key === 'Escape' && points.length) { event.stopPropagation(); setPoints([]); }
      }}
      onPointerDown={event => {
        if (readOnly || event.button !== 0 || !label || regions.length >= 80 || points.length >= 200) return;
        const geometry = event.currentTarget.getBoundingClientRect();
        if (geometry.width <= 0 || geometry.height <= 0) return;
        event.currentTarget.focus();
        setPoints(value => [...value, { x: Math.max(0, Math.min(1, (event.clientX - geometry.left) / geometry.width)),
          y: Math.max(0, Math.min(1, (event.clientY - geometry.top) / geometry.height)) }]);
      }}>
      <AssetImage hash={sample.hash} alt={sample.name} />
      <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">
        {regions.map(region => <polygon key={region.id} points={coords(region.points)} fill={labels.find(item => item.id === region.labelId)?.color}
          stroke="white" strokeWidth={1.5} vectorEffect="non-scaling-stroke" opacity={0.65} />)}
        {points.length > 0 && <><polyline points={coords(points)} stroke={label?.color ?? 'white'} fill="none" strokeWidth={2} vectorEffect="non-scaling-stroke" />
          {points.map((point, index) => <circle key={index} cx={point.x * 1000} cy={point.y * 1000} r="7" fill={label?.color ?? 'white'} />)}</>}
      </svg>
    </div>
    {!readOnly && <><small>{label ? 'Click around a region, then close the polygon. Newer regions take precedence where they overlap.' : 'Add a class in Data to annotate a region.'}</small>
    <div className="row-actions">
      <button className="button small" onClick={finish} disabled={points.length < 3 || !label}>Close polygon</button>
      <button className="button small" onClick={() => setPoints(value => value.slice(0, -1))} disabled={!points.length}>Undo point</button>
      <button className="button small" onClick={() => setPoints([])} disabled={!points.length}>Discard polygon</button>
      <button className="button small" onClick={() => save([])} disabled={sample.regions !== undefined || points.length > 0}>Mark as background</button>
    </div></>}
    {regions.length > 0 && <ul className="health-list">{regions.map((region, index) => <li key={region.id}>
      <span>{labels.find(item => item.id === region.labelId)?.name} · {region.points.length} points</span>
      {!readOnly && <button className="button small" aria-label={`Remove region ${index + 1}`} onClick={() => save(regions.filter(item => item.id !== region.id))}>Remove</button>}
    </li>)}</ul>}
  </section>;
}
