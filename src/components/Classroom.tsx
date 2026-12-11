import { useEffect, useState } from 'react';
import Papa from 'papaparse';
import { Modal } from '../App';
import {
  assignmentLink, bestValidationLoss, classroomSubmissions, classroomTemplates, gradeSubmission, readSubmission,
  removeSubmission, saveClassroomSubmissions, type Submission,
} from '../data/classroom';
import { download } from '../data/download';
import type { Template } from '../data/templates';
import { errorMessage } from '../domain';
import { NumberField } from './ModelBuilder';

export default function Classroom({ close }: { close: () => void }) {
  const [dataset, setDataset] = useState<Template['id']>('flowers');
  const [seed, setSeed] = useState(42);
  const [results, setResults] = useState<Submission[]>([]);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [problem, setProblem] = useState('');
  const link = assignmentLink(dataset, seed);

  useEffect(() => {
    let active = true;
    void classroomSubmissions().then(rows => { if (active) setResults(rows); })
      .catch(error => { if (active) setProblem(errorMessage(error)); });
    return () => { active = false; };
  }, []);

  async function load(action: () => Promise<void>) {
    setBusy(true);
    setProblem('');
    try {
      await action();
      setResults(await classroomSubmissions());
    } catch (error) { setProblem(errorMessage(error)); }
    finally { setBusy(false); }
  }

  async function collect(files: File[]) {
    setProblem('');
    const accepted: Submission[] = [];
    const problems: string[] = [];
    for (const file of files.slice(0, 50)) {
      try { accepted.push(await readSubmission(file)); }
      catch (error) { problems.push(`${file.name} · ${errorMessage(error)}`); }
    }
    await saveClassroomSubmissions(accepted);
    setProblem(problems.join('\n'));
  }

  function gradebook() {
    const rows = results.map(item => ({
      File: item.filename, Assignment: item.assignment.code, Project: item.project, Run: item.run,
      'Best validation loss': bestValidationLoss(item) ?? '', 'Latest epoch': item.metrics.at(-1)?.epoch ?? '',
      'Grade out of 100': item.grade ?? '',
    }));
    download(Papa.unparse(rows, { escapeFormulae: true }), 'forge-classroom-gradebook.csv', 'text/csv');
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
      <label>Result bundles<input type="file" accept=".zip,application/zip" multiple disabled={busy} onChange={event => {
        const files = Array.from(event.currentTarget.files ?? []);
        event.currentTarget.value = '';
        if (files.length) void load(() => collect(files));
      }} /></label>
      {results.length > 0 && <>
        <div className="table-wrap"><table aria-label="Classroom submissions">
          <thead><tr><th scope="col">File</th><th scope="col">Assignment</th><th scope="col">Best validation loss</th><th scope="col">Last epoch</th><th scope="col">Grade / 100</th><th scope="col">Manage</th></tr></thead>
          <tbody>{results.map(item => <tr key={item.id}>
            <th scope="row">{item.filename}</th><td>{item.assignment.code}</td>
            <td>{bestValidationLoss(item)?.toFixed(3) ?? '—'}</td><td>{item.metrics.at(-1)?.epoch ?? '—'}</td>
            <td><input type="number" min={0} max={100} step="any" key={item.grade ?? 'empty'} defaultValue={item.grade ?? ''}
              aria-label={`Grade for ${item.filename}`} disabled={busy} onBlur={event => {
                const input = event.currentTarget;
                if (!input.reportValidity()) return;
                const grade = input.value === '' ? undefined : input.valueAsNumber;
                if (grade !== item.grade) void load(() => gradeSubmission(item.id, grade));
              }} onKeyDown={event => { if (event.key === 'Enter') event.currentTarget.blur(); }} /></td>
            <td><button className="button small" disabled={busy} aria-label={`Remove ${item.filename}`} onClick={() => {
              void load(() => removeSubmission(item.id));
            }}>Remove</button></td>
          </tr>)}</tbody>
        </table></div>
        <div><button className="button" disabled={busy} onClick={gradebook}>Download gradebook CSV</button></div>
      </>}
    </section>
    {problem && <p className="negative" role="alert">{problem}</p>}
  </div></Modal>;
}
