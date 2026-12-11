import { useEffect, useRef, useState } from 'react';
import { Modal } from '../App';
import { errorMessage } from '../domain';
import { hubRows, hubSplits } from '../data/hub-dataset';
import { NumberField } from './ModelBuilder';

export default function HubDataset({ text, close, accept }: {
  text: boolean; close: () => void; accept: (columns: string[], rows: string[][], source: string) => void;
}) {
  const [dataset, setDataset] = useState('');
  const [token, setToken] = useState('');
  const [sources, setSources] = useState<Awaited<ReturnType<typeof hubSplits>>>([]);
  const [selected, setSelected] = useState(0);
  const [offset, setOffset] = useState(0);
  const [length, setLength] = useState(100);
  const [read, setRead] = useState<Awaited<ReturnType<typeof hubRows>>>();
  const [textField, setTextField] = useState('');
  const [labelField, setLabelField] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const running = useRef<AbortController>(null);
  const split = sources[selected];

  useEffect(() => () => running.current?.abort(), []);
  async function open(action: (signal: AbortSignal) => Promise<void>) {
    if (running.current) return;
    const controller = new AbortController();
    running.current = controller;
    setBusy(true);
    setError('');
    try { await action(controller.signal); }
    catch (cause) {
      const secret = token.trim();
      if (!controller.signal.aborted) setError(secret ? errorMessage(cause).replaceAll(secret, '[token]') : errorMessage(cause));
    } finally { running.current = null; setBusy(false); }
  }

  return <Modal title="Import Hugging Face dataset" close={close}><div className="form-stack">
    <label>Dataset repository<input placeholder="owner/dataset" value={dataset} disabled={busy} onChange={event => {
      setDataset(event.target.value);
      setSources([]);
      setRead(undefined);
    }} /></label>
    <label>Read token (optional)<input type="password" autoComplete="off" value={token} disabled={busy} onChange={event => setToken(event.target.value)} /></label>
    <button className="button" disabled={busy || !dataset.trim()} onClick={() => { void open(async signal => {
      setRead(undefined);
      setSources([]);
      const items = await hubSplits(dataset, token, signal);
      if (!items.length) throw new Error('This dataset has no available splits.');
      setSources(items);
      setSelected(0);
    }); }}>Find splits</button>
    {split && <>
      <label>Source split<select aria-label="Source split" value={selected} disabled={busy} onChange={event => {
        setSelected(Number(event.target.value));
        setRead(undefined);
      }}>{sources.map((item, index) => <option key={index} value={index}>{item.config} / {item.split}</option>)}</select></label>
      <div className="field-grid">
        <NumberField label="Row offset" value={offset} min={0} max={100000000} update={value => { setOffset(value); setRead(undefined); }} />
        <NumberField label="Rows to read" value={length} min={1} max={100} update={value => { setLength(value); setRead(undefined); }} />
      </div>
      <button className="button" disabled={busy} onClick={() => { void open(async signal => {
        setRead(undefined);
        const result = await hubRows(split, token, offset, length, signal);
        setRead(result);
        setTextField(result.columns.find(column => column === 'text') ?? result.columns[0]);
        setLabelField(result.columns.find(column => column === 'label') ?? result.columns[1] ?? '');
      }); }}>Read source rows</button>
    </>}
    {read && split && <section className="form-stack" aria-label="Dataset import preview">
      <p>{read.rows.length} rows from {split.config} / {split.split}</p>
      <p className="muted">Forge uses its own local split assignments for imported rows.</p>
      {text ? <>
        <label>Text column<select aria-label="Text column" value={textField} onChange={event => setTextField(event.target.value)}>
          {read.columns.map(column => <option key={column}>{column}</option>)}
        </select></label>
        <label>Label column<select aria-label="Label column" value={labelField} onChange={event => setLabelField(event.target.value)}>
          <option value="">Choose a label column</option>
          {read.columns.map(column => <option key={column}>{column}</option>)}
        </select></label>
      </> : <small>{read.columns.join(', ')}</small>}
      <button className="button primary" disabled={text && (!labelField || labelField === textField)} onClick={() => {
        const indices = [read.columns.indexOf(textField), read.columns.indexOf(labelField)];
        accept(text ? ['text', 'label'] : read.columns, text ? read.rows.map(row => indices.map(index => row[index])) : read.rows,
          `${split.dataset}/${split.config}/${split.split}`);
      }}>Import source rows</button>
    </section>}
    {busy && <p role="status" className="muted">Reading from Hugging Face…</p>}
    {error && <p role="alert" className="negative">{error}</p>}
  </div></Modal>;
}
