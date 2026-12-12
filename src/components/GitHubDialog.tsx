import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Modal } from '../App';
import { errorMessage, type Project } from '../domain';
import type { pushExperiment } from '../data/github';

type Props = { close: () => void } & ({ project: Project } | { onImport: (project: Project) => Promise<void> });

export function GitHubDialog(props: Props) {
  const push = 'project' in props;
  const [repo, setRepo] = useState('');
  const [branch, setBranch] = useState('');
  const [base, setBase] = useState('');
  const [secret, setSecret] = useState('');
  const [backup, setBackup] = useState(false);
  const [draft, setDraft] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<Awaited<ReturnType<typeof pushExperiment>>>();
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setError('');
    setResult(undefined);
    const token = secret.trim();
    const redact = (message: string) => token ? message.replaceAll(token, '[token]') : message;
    try {
      const github = await import('../data/github');
      if ('project' in props) {
        const published = await github.pushExperiment(repo, token, branch, base, props.project, draft, controller.signal, backup);
        if (!controller.signal.aborted) setResult({ ...published, draftError: published.draftError && redact(published.draftError) });
      } else {
        const project = await github.pullExperiment(repo, token, branch, controller.signal, backup);
        if (!controller.signal.aborted) await props.onImport(project);
      }
    } catch (cause) {
      if (!controller.signal.aborted) setError(redact(errorMessage(cause)));
    } finally { request.current = null; setBusy(false); setSecret(''); }
  }

  return <Modal title={push ? 'Publish a GitHub experiment' : 'Import a GitHub experiment'} close={props.close}>
    <form className="form-stack" onSubmit={event => { void submit(event); }}>
      <label>Repository<input autoFocus required value={repo} placeholder="owner/repository" disabled={busy} onChange={event => setRepo(event.target.value)} /></label>
      <label>{push ? 'New experiment branch' : 'Branch (optional)'}<input value={branch} placeholder={push ? 'forge/first-experiment' : 'Default branch'} required={push} disabled={busy} onChange={event => setBranch(event.target.value)} /></label>
      {push && <label>Base branch (optional)<input value={base} placeholder="Default branch" disabled={busy} onChange={event => setBase(event.target.value)} /></label>}
      <label>{push ? 'GitHub write token' : 'GitHub read token (private repositories)'}
        <input type="password" autoComplete="off" required={push} value={secret} disabled={busy} onChange={event => setSecret(event.target.value)} />
      </label>
      <p>{push ? 'GitHub receives the project settings and run measurements in forge/project.json on a new branch.' : 'Copy saved project settings from forge/project.json into a new local project.'}</p>
      <label className="checkline"><input type="checkbox" checked={backup} disabled={busy} onChange={event => setBackup(event.target.checked)} /> {push ? 'Include a full project backup' : 'Restore dataset and checkpoints'}</label>
      {push && backup && <small>GitHub receives a backup of up to 32 MB with your examples, test cases, and checkpoints. Anyone who can read the branch can download it. <a href="https://github.com/hassanraza-ai/gui-ai-trainer/tree/main#github-experiments">Use Git LFS for larger backups</a>.</small>}
      {push && <label className="checkline"><input type="checkbox" checked={draft} disabled={busy} onChange={event => setDraft(event.target.checked)} /> Open a draft pull request</label>}
      <button className="button primary" disabled={busy}>{push ? 'Publish experiment' : 'Import experiment'}</button>
      {busy && <p className="muted" role="status">{push ? 'Publishing the experiment…' : 'Downloading the experiment…'}</p>}
      {error && <p className="negative" role="alert">{error}</p>}
      {result && <div className="form-stack" role="status">
        <a href={result.branchUrl} target="_blank" rel="noreferrer">Open experiment branch</a>
        {result.pullUrl ? <a href={result.pullUrl} target="_blank" rel="noreferrer">Open draft pull request</a> :
          <a href={result.compareUrl} target="_blank" rel="noreferrer">Compare branches on GitHub</a>}
        {result.draftError && <small>{result.draftError}</small>}
      </div>}
    </form>
  </Modal>;
}
