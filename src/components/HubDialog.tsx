import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Modal } from '../App';
import { errorMessage, type Project, type Run } from '../domain';
import { getRunCheckpoint } from '../ml/session';

type HubDialogProps = { close: () => void } & (
  | { mode: 'publish'; project: Project; run: Run }
  | { mode: 'restore'; onRestore: (project: Project) => Promise<void> }
);

export function HubDialog(props: HubDialogProps) {
  const [repository, setRepository] = useState('');
  const [secret, setSecret] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState('');
  const [url, setUrl] = useState('');
  const pending = useRef<AbortController | null>(null);
  const publish = props.mode === 'publish';
  useEffect(() => () => pending.current?.abort(), []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (pending.current || (publish && !confirmed)) return;
    setBusy(true);
    setFailure('');
    setUrl('');
    const operation = new AbortController();
    pending.current = operation;
    const token = secret.trim();
    try {
      const hub = await import('../ml/hub');
      if (props.mode === 'publish') {
        const checkpoint = await getRunCheckpoint(props.run);
        const destination = await hub.publishModel(repository, token, props.project, props.run, checkpoint, operation.signal);
        if (!operation.signal.aborted) setUrl(destination);
      } else {
        const restored = await hub.restoreModel(repository, token, operation.signal);
        if (!operation.signal.aborted) await props.onRestore(restored);
      }
    } catch (error) {
      if (!operation.signal.aborted) {
        const message = errorMessage(error);
        setFailure(token ? message.replaceAll(token, '[token]') : message);
      }
    } finally {
      pending.current = null;
      setSecret('');
      setBusy(false);
    }
  }

  return <Modal title={publish ? 'Publish to Hugging Face' : 'Import from Hugging Face'} close={props.close}>
    <form className="form-stack" onSubmit={event => { void submit(event); }}>
      <label>Model repository<input required autoFocus disabled={busy} value={repository} placeholder="owner/model" onChange={event => setRepository(event.target.value)} /></label>
      <label>{publish ? 'Write access token' : 'Read access token (private repositories)'}
        <input type="password" autoComplete="off" required={publish} disabled={busy} value={secret} onChange={event => setSecret(event.target.value)} />
      </label>
      {publish ? <>
        <p>Use an existing model repository. Forge uploads the selected checkpoint, an ONNX model, and a model card into its forge folder.</p>
        <label className="checkline"><input type="checkbox" disabled={busy} checked={confirmed} onChange={event => setConfirmed(event.target.checked)} /> Upload weights and class names using this repository’s visibility</label>
      </> : <p>Import a checkpoint previously published from Forge as a new local project.</p>}
      <button className="button primary" disabled={busy || (publish && (!confirmed || !secret.trim()))}>{publish ? 'Publish model' : 'Import model'}</button>
      {busy && <p className="muted" role="status">{publish ? 'Preparing and uploading the model…' : 'Downloading the model…'}</p>}
      {failure && <p className="negative" role="alert">{failure}</p>}
      {url && <p role="status"><a href={url} target="_blank" rel="noreferrer">Open published files on Hugging Face</a></p>}
    </form>
  </Modal>;
}
