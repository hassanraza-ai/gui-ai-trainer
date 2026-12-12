import { useRef, useState, type PointerEvent } from 'react';
import { Trash2 } from 'lucide-react';
import { uid, type BoxAnnotation, type Label, type Sample } from '../domain';
import { boundedBox, type Bounds, type Point } from '../detection/boxes';
import { AssetImage } from './media';

type Drag = { id?: string; from: Point; now: Point };
const fraction = (value: number) => 100 * value + '%';

function placement(box: Bounds) {
  return { left: fraction(box.x), top: fraction(box.y), width: fraction(box.width), height: fraction(box.height) };
}

export function BoxEditor({ sample, labels, save, clipboard, copy, readOnly = false }: {
  sample: Sample; labels: Label[]; save: (boxes: BoxAnnotation[]) => void;
  clipboard: BoxAnnotation[] | undefined; copy: (boxes: BoxAnnotation[]) => void; readOnly?: boolean;
}) {
  const boxes = sample.boxes ?? [];
  const [labelId, setLabelId] = useState('');
  const [selected, setSelected] = useState('');
  const [drag, setDrag] = useState<Drag>();
  const frame = useRef<HTMLDivElement>(null);
  const active = boxes.find(item => item.id === selected);
  const label = labels.find(item => item.id === labelId) ?? labels[0];
  const draft = drag && boundedBox(drag.from, drag.now);

  function point(event: PointerEvent) {
    const rect = frame.current!.getBoundingClientRect();
    return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height };
  }

  function begin(event: PointerEvent, box?: BoxAnnotation, side?: 'topLeft' | 'bottomRight') {
    if (readOnly || event.button !== 0 || !label || (!box && boxes.length >= 300)) return;
    event.preventDefault();
    event.stopPropagation();
    frame.current!.setPointerCapture(event.pointerId);
    frame.current!.focus();
    const now = point(event);
    const from = box && side ? side === 'topLeft' ? { x: box.x + box.width, y: box.y + box.height } : { x: box.x, y: box.y } : now;
    setDrag({ id: box?.id, from, now });
  }

  function complete(event: PointerEvent) {
    if (!drag || !label) return;
    const bounds = boundedBox(drag.from, point(event));
    setDrag(undefined);
    if (bounds.width < 0.005 || bounds.height < 0.005) return;
    if (drag.id) save(boxes.map(box => box.id === drag.id ? { ...box, ...bounds } : box));
    else {
      const box = { id: uid(), labelId: label.id, ...bounds };
      save([...boxes, box]);
      setSelected(box.id);
    }
  }

  return <section className="form-stack" aria-label="Bounding box editor">
    {!readOnly && <div className="row-actions">
      <label>Box class<select value={label?.id ?? ''} onChange={event => setLabelId(event.target.value)}>
        {!labels.length && <option value="">Add a class in Data</option>}
        {labels.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
      <button className="button small" disabled={!boxes.length} onClick={() => copy(boxes)}>Copy boxes</button>
      <button className="button small" disabled={!clipboard?.length || boxes.length + clipboard.length > 300} onClick={() => {
        if (clipboard) save([...boxes, ...clipboard.filter(box => labels.some(item => item.id === box.labelId)).map(box => ({ ...box, id: uid() }))]);
      }}>Paste boxes</button>
      <button className="button small" disabled={boxes.length > 0 || sample.boxes !== undefined} onClick={() => save([])}>Mark as background</button>
    </div>}
    <div className="box-frame" ref={frame} tabIndex={0} role="group" aria-label="Box drawing area"
      onPointerDown={event => begin(event)} onPointerMove={event => { if (drag) setDrag({ ...drag, now: point(event) }); }}
      onPointerUp={complete} onPointerCancel={() => setDrag(undefined)}
      onKeyDown={event => {
        const next = labels[Number(event.key) - 1];
        if (/^[1-9]$/.test(event.key) && next) { event.stopPropagation(); setLabelId(next.id); }
      }}>
      <AssetImage hash={sample.hash} alt={sample.name} />
      {boxes.map((box, index) => {
        const name = labels.find(item => item.id === box.labelId);
        const current = box.id === active?.id;
        return <div className="box-outline" key={box.id} style={{ ...placement(drag?.id === box.id && draft ? draft : box), borderColor: name?.color }}>
          <button className="box-name" onPointerDown={event => event.stopPropagation()} onClick={() => setSelected(box.id)} aria-label={`Select box ${index + 1}, ${name?.name}`} aria-pressed={current}>{name?.name}</button>
          {current && !readOnly && <><span className="box-corner nw" onPointerDown={event => begin(event, box, 'topLeft')} />
            <span className="box-corner se" onPointerDown={event => begin(event, box, 'bottomRight')} /></>}
        </div>;
      })}
      {draft && !drag?.id && <span className="box-outline" style={{ ...placement(draft), borderColor: label?.color }} />}
    </div>
    {!readOnly && <small>{labels.length ? 'Drag to draw a box. Use 1–9 to choose a class. Select a box to resize its corners or edit its coordinates.' : 'Close this image and add a class in Data to draw boxes.'}</small>}
    {active && !readOnly && <fieldset className="form-stack"><legend>Selected box</legend>
      <label>Assigned class<select value={active.labelId} onChange={event => save(boxes.map(box => box.id === active.id ? { ...box, labelId: event.target.value } : box))}>
        {labels.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
      <div className="field-grid">{(['x', 'y', 'width', 'height'] as const).map(key => <label key={key}>{key === 'x' ? 'Left %' : key === 'y' ? 'Top %' : key === 'width' ? 'Width %' : 'Height %'}
        <input type="number" min={0} max={100} step="any" key={active[key]} defaultValue={(active[key] * 100).toFixed(2)} onBlur={event => {
          const candidate = { ...active, [key]: event.currentTarget.valueAsNumber / 100 };
          if (!event.currentTarget.validity.valid || !Number.isFinite(candidate[key]) || candidate.width <= 0 || candidate.height <= 0 || candidate.x + candidate.width > 1 || candidate.y + candidate.height > 1) {
            event.currentTarget.value = (active[key] * 100).toFixed(2);
          } else if (event.currentTarget.value !== (active[key] * 100).toFixed(2)) save(boxes.map(box => box.id === candidate.id ? candidate : box));
        }} />
      </label>)}</div>
      <button className="button small danger" onClick={() => { save(boxes.filter(box => box.id !== active.id)); setSelected(''); }}><Trash2 size={14} /> Remove box</button>
    </fieldset>}
  </section>;
}
