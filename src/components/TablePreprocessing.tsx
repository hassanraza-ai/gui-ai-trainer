import { useEffect, useMemo, useState } from 'react';
import type { UpdateProject } from '../App';
import type { installedTableNodes } from '../data/extensions';
import { datasetHealth, readRow } from '../data/dataset';
import { errorMessage, type Project } from '../domain';
import { featureWidth, fitTable } from '../ml/preprocess';

const example = `export function transformFeatures(rows) {
  return rows.map(row => row.map(value => Math.max(-3, Math.min(3, value))));
}`;
const displayNumber = (value: number) => new Intl.NumberFormat(undefined, { maximumSignificantDigits: 5 }).format(value);

export function TablePreprocessing({ project, update }: { project: Project; update: UpdateProject }) {
  const { columns, samples, task, target } = project;
  const [open, setOpen] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [nodes, setNodes] = useState<Awaited<ReturnType<typeof installedTableNodes>>>([]);
  const [source, setSource] = useState<{ samples: Project['samples']; rows: string[][] }>();
  const [failure, setFailure] = useState('');
  const [nodeError, setNodeError] = useState('');

  useEffect(() => {
    if (!open || source?.samples === samples) return;
    let canceled = false;
    setFailure('');
    async function load() {
      const rows = [];
      for (const sample of datasetHealth(project).labeled) {
        if (canceled) return;
        if (sample.split === 'train') rows.push(await readRow(sample.hash));
      }
      if (!canceled) setSource({ samples, rows });
    }
    void load().catch(error => { if (!canceled) setFailure(errorMessage(error)); });
    return () => { canceled = true; };
  }, [open, samples, task, project.labels, source?.samples]);

  useEffect(() => {
    if (!advanced) return;
    let active = true;
    void import('../data/extensions').then(({ installedTableNodes }) => installedTableNodes())
      .then(items => { if (active) setNodes(items); })
      .catch(error => { if (active) setNodeError(errorMessage(error)); });
    return () => { active = false; };
  }, [advanced]);

  const preview = useMemo(() => {
    if (source?.samples !== samples) return;
    if (!source.rows.length) return { error: 'Add labeled training rows to preview these transformations.' };
    try { return { prep: fitTable({ task, columns, target }, source.rows), count: source.rows.length }; }
    catch (error) { return { error: errorMessage(error) }; }
  }, [columns, samples, source, target, task]);
  const fitted = preview?.prep;
  const pinned = project.graph.tableExtension;
  const selection = pinned ? `${pinned.id}@${pinned.version}` : '';
  const missing = pinned && !nodes.some(item => item.id === pinned.id && item.version === pinned.version);

  return <section className="panel padding" aria-label="Tabular preprocessing">
    <div className="section-title"><div><h2>Tabular preprocessing</h2><p>{(project.graph.tableTransform || pinned) ? 'This project contains a custom transform for encoded features.' : 'Choose how each feature is encoded for new runs.'}</p></div>
      <button className="button small" aria-expanded={open} onClick={() => setOpen(value => !value)}>{open ? 'Hide preview' : 'Preview encoding'}</button>
    </div>
    <div className="table-wrap"><table><thead><tr><th scope="col">Column</th><th scope="col">Transformation</th>{open && <th scope="col">Fitted from training rows</th>}</tr></thead>
      <tbody>{columns.map(column => {
        const feature = fitted?.features.find(item => item.name === column.name);
        const encoding = column.kind === 'number' ? 'number' : column.encoding ?? 'one-hot';
        return <tr key={column.name}><th scope="row">{column.name}</th>
          <td>{column.name === target ? 'Target' : <select aria-label={`Encoding for ${column.name}`} value={encoding} onChange={event => {
            const choice = event.target.value;
            update(value => ({ ...value, columns: value.columns.map(item => item.name === column.name ? {
              ...item, kind: choice === 'number' ? 'number' : 'category', encoding: choice === 'ordinal' ? 'ordinal' : undefined,
            } : item) }));
          }}><option value="number">Standardize numeric</option><option value="one-hot">One-hot categorical</option><option value="ordinal">Ordinal categorical</option></select>}</td>
          {open && <td>{feature?.kind === 'number' ? <>Mean {displayNumber(feature.mean)} · scale {displayNumber(feature.scale)} · missing uses mean</> :
            feature?.kind === 'category' ? <>{feature.values.length} categories · {featureWidth(feature)} {featureWidth(feature) === 1 ? 'input' : 'inputs'} · {feature.encoding === 'ordinal' ? 'alphabetical codes from 1, unknown uses 0' : 'extra input for unknown values'}</> :
              column.name === target && fitted?.target ? <>Mean {displayNumber(fitted.target.mean)} · scale {displayNumber(fitted.target.scale)}</> : '—'}</td>}
        </tr>;
      })}</tbody></table></div>
    <details className="top-gap" onToggle={event => setAdvanced(event.currentTarget.open)}>
      <summary>Advanced custom table transform</summary>
      {(pinned || nodes.length > 0) && <label className="field top-gap">Table transform extension<select value={selection} onChange={event => {
        const selected = event.target.value;
        const node = nodes.find(item => `${item.id}@${item.version}` === selected);
        const tableExtension = node && { id: node.id, version: node.version };
        update(value => ({ ...value, graph: { ...value.graph, tableExtension } }));
      }}>
        <option value="">Use project preprocessing</option>
        {missing && <option value={selection} disabled>{selection} is unavailable</option>}
        {nodes.map(item => <option key={item.id} value={`${item.id}@${item.version}`}>{item.name} · {item.version}</option>)}
      </select></label>}
      {nodeError && <p role="alert" className="negative">{nodeError}</p>}
      <form className="form-stack top-gap" key={project.graph.tableTransform ?? project.id} onSubmit={event => {
        event.preventDefault();
        const tableTransform = new FormData(event.currentTarget).get('source')?.toString().trim();
        if (tableTransform) update(value => ({ ...value, graph: { ...value.graph, tableTransform, tableExtension: undefined } }));
      }}>
        <p className="muted">The Transform node runs JavaScript after encoding. Return the same number of rows and finite features. Project backups include this code.</p>
        <label>Table transform source<textarea name="source" rows={5} required maxLength={16384}
          defaultValue={project.graph.tableTransform ?? example} spellCheck={false} /></label>
        <div className="row-actions">
          <button type="submit" className="button">Save table transform</button>
          {project.graph.tableTransform && <button type="button" className="button" onClick={() => {
            update(value => ({ ...value, graph: { ...value.graph, tableTransform: undefined } }));
          }}>Remove table transform</button>}
        </div>
        {pinned ? <p role="status">New runs use {selection}.</p>
          : project.graph.tableTransform && <p role="status">Custom table transform saved for new runs.</p>}
      </form>
    </details>
    {open && <p className="muted top-gap" role="status">{failure || preview?.error || (fitted ? `${fitted.inputSize} encoded inputs from ${preview.count} training rows.` : 'Reading training rows…')}</p>}
  </section>;
}
