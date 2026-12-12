import { useMemo, useState } from 'react';
import { History } from 'lucide-react';
import type { Log, UpdateProject } from '../App';
import { compareDatasetSnapshots, datasetHash, snapshotDataset } from '../data/dataset';
import { errorMessage, maxDatasetSnapshots, type Project } from '../domain';

export function DatasetVersions({ project, update, log }: { project: Project; update: UpdateProject; log: Log }) {
  const versions = project.datasetSnapshots ?? [];
  const latest = versions.at(-1);
  const [baseline, setBaseline] = useState<number>();
  const [comparison, setComparison] = useState<number>();
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState('');
  const before = versions.find(item => item.version === baseline) ?? versions.at(-2);
  const after = versions.find(item => item.version === comparison) ?? latest;
  const changes = useMemo(() => before && after ? compareDatasetSnapshots(before, after) : undefined, [before, after]);
  const names = useMemo(() => new Map(project.samples.map(item => [item.id, item.name])), [project.samples]);

  async function save() {
    setSaving(true);
    setMessage('');
    try {
      const hash = await datasetHash(project);
      if (hash === latest?.hash) {
        setMessage(`The current dataset matches v${latest.version}.`);
        return;
      }
      const snapshot = await snapshotDataset(project, hash);
      update(value => {
        const items = value.datasetSnapshots ?? [];
        const previous = items.at(-1);
        if (previous?.hash === snapshot.hash) return value;
        const version = (previous?.version ?? 0) + 1;
        if (!Number.isSafeInteger(version)) throw new Error('This dataset has reached the version number limit.');
        return { ...value, datasetSnapshots: [...items.slice(1 - maxDatasetSnapshots), { ...snapshot, version }] };
      }, false);
      setBaseline(undefined);
      setComparison(undefined);
    } catch (error) { log(errorMessage(error), 'error'); }
    finally { setSaving(false); }
  }

  return <section className="panel padding form-stack" aria-label="Dataset versions">
    <div className="section-title"><h2>Dataset versions</h2><History size={17} /></div>
    <button className="button" disabled={saving || (!project.samples.length && !latest)} onClick={() => { void save(); }}>
      {saving ? 'Saving version…' : 'Save dataset version'}
    </button>
    {message && <small role="status">{message}</small>}
    {latest && <small>Latest version v{latest.version} · {latest.samples.length} examples · <code title={latest.hash}>{latest.hash.slice(0, 12)}</code></small>}
    {versions.length > 1 && <div className="field-grid">
      <label>Baseline version<select value={before?.version} onChange={event => setBaseline(Number(event.target.value))}>
        {versions.map(item => <option key={item.version} value={item.version}>v{item.version}</option>)}
      </select></label>
      <label>Compare with<select value={after?.version} onChange={event => setComparison(Number(event.target.value))}>
        {versions.map(item => <option key={item.version} value={item.version}>v{item.version}</option>)}
      </select></label>
    </div>}
    {changes && <>
      <ul className="health-list" aria-label="Changes between versions">
        {(Object.keys(changes.counts) as Array<keyof typeof changes.counts>).map(key =>
          <li key={key}><span>{changes.labels[key]}</span><strong>{changes.counts[key]}</strong></li>)}
        {changes.definitionChanged && <li><span>Label definitions or table columns changed</span></li>}
      </ul>
      {changes.examples.length > 0 && <details>
        <summary>Changed examples ({changes.changedExamples})</summary>
        <ul className="issues">{changes.examples.map(item => <li key={item.id}>
          <strong>{names.get(item.id) ?? item.hash.slice(0, 12)}</strong> · {item.changes.join(', ')}
        </li>)}</ul>
        {changes.changedExamples > changes.examples.length && <small>Showing the first {changes.examples.length} examples.</small>}
      </details>}
    </>}
  </section>;
}
