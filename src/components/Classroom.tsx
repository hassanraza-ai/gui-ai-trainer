import { useState } from 'react';
import { Modal } from '../App';
import { assignmentLink, classroomTemplates, readSubmission, type Submission } from '../data/classroom';
import type { Template } from '../data/templates';
import { errorMessage } from '../domain';
import { NumberField } from './ModelBuilder';

export default function Classroom({ close }: { close: () => void }) {
  const [dataset, setDataset] = useState<Template['id']>('flowers');
  const [seed, setSeed] = useState(42);
  const [results, setResults] = useState<Submission[]>([]);
  const [copied, setCopied] = useState(false);
  const [problem, setProblem] = useState('');
  const link = assignmentLink(dataset, seed);

  async function collect(files: File[]) {
    setProblem('');
    const accepted: Submission[] = [];
    const problems: string[] = [];
    for (const file of files.slice(0, 50)) {
      try { accepted.push(await readSubmission(file)); }
      catch (error) { problems.push(`${file.name} · ${errorMessage(error)}`); }
    }
    setResults(items => [...items, ...accepted].slice(0, 200));
    setProblem(problems.join('\n'));
  }

  return <Modal title="Classroom" close={close}><div className="form-stack">
    <section className="form-stack" aria-label="Create an assignment">
      <h3>Create an assignment</h3>
      <label>Sample dataset<select aria-label="Sample dataset" value={dataset} onChange={event => {
        setDataset(event.target.value as Template['id']);
        setCopied(false);
      }}>{classroomTemplates.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
      <NumberField label="Assignment seed" value={seed} min={0} max={2147483600} update={value => { setSeed(value); setCopied(false); }} />
      <label>Assignment link<input readOnly value={link} onFocus={event => event.target.select()} /></label>
      <button className="button" onClick={() => { void navigator.clipboard.writeText(link).then(() => setCopied(true)).catch(() => setProblem('Select and copy the assignment link.')); }}>{copied ? 'Copied' : 'Copy assignment link'}</button>
    </section>
    <section className="form-stack" aria-label="Review submissions">
      <h3>Review submissions</h3>
      <label>Result bundles<input type="file" accept=".zip,application/zip" multiple onChange={event => {
        const files = Array.from(event.currentTarget.files ?? []);
        event.currentTarget.value = '';
        void collect(files);
      }} /></label>
      {results.length > 0 && <div className="table-wrap"><table aria-label="Classroom submissions">
        <thead><tr><th>File</th><th>Assignment</th><th>Best validation loss</th><th>Last epoch</th></tr></thead>
        <tbody>{results.map((item, index) => {
          const scores = item.metrics.flatMap(point => point.valLoss === null ? [] : [point.valLoss]);
          return <tr key={index}><th scope="row">{item.filename}</th><td>{item.assignment.code}</td>
            <td>{scores.length ? Math.min(...scores).toFixed(3) : '—'}</td><td>{item.metrics.at(-1)?.epoch}</td></tr>;
        })}</tbody>
      </table></div>}
    </section>
    {problem && <p className="negative" role="alert">{problem}</p>}
  </div></Modal>;
}
