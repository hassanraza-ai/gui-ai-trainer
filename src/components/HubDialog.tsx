import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Modal } from '../App';
import { errorMessage, type Project, type Run } from '../domain';
import { getRunCheckpoint } from '../ml/session';
import { publishingLicenses } from '../data/publishing-license';

type HubDialogProps = { close: () => void } & (
  | { mode: 'publish'; project: Project; run: Run }
  | { mode: 'publish-dataset'; project: Project }
  | { mode: 'restore'; onRestore: (project: Project) => Promise<void> }
);

export function HubDialog(props: HubDialogProps) {
  const [repository, setRepository] = useState('');
  const [secret, setSecret] = useState('');
  const [license, setLicense] = useState('');
  const [datasetLicense, setDatasetLicense] = useState('unknown');
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState('');
  const [url, setUrl] = useState('');
  const pending = useRef<AbortController | null>(null);
  const publish = props.mode !== 'restore';
  const dataset = props.mode === 'publish-dataset';
  useEffect(() => () => pending.current?.abort(), []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (pending.current || (publish && (!confirmed || !license))) return;
    setBusy(true);
    setFailure('');
    setUrl('');
    const operation = new AbortController();
    pending.current = operation;
    const token = secret.trim();
    try {
      if (props.mode === 'publish-dataset') {
        const { publishDataset } = await import('../data/publish-hub-dataset');
        const destination = await publishDataset(props.project, repository, token, license, operation.signal);
        if (!operation.signal.aborted) setUrl(destination);
      } else if (props.mode === 'publish') {
        const hub = await import('../ml/hub');
        const checkpoint = await getRunCheckpoint(props.run);
        const destination = await hub.publishModel(repository, token, props.project, props.run, checkpoint,
          { model: license, dataset: datasetLicense }, operation.signal);
        if (!operation.signal.aborted) setUrl(destination);
      } else {
        const hub = await import('../ml/hub');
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

  return <Modal title={dataset ? 'Publish dataset to Hugging Face' : publish ? 'Publish to Hugging Face' : 'Import from Hugging Face'} close={props.close}>
    <form className="form-stack" onSubmit={event => { void submit(event); }}>
      <label>{dataset ? 'Dataset repository' : 'Model repository'}<input required autoFocus disabled={busy} value={repository} placeholder={dataset ? 'owner/dataset' : 'owner/model'} onChange={event => setRepository(event.target.value)} /></label>
      <label>{publish ? 'Write access token' : 'Read access token (private repositories)'}
        <input type="password" autoComplete="off" required={publish} disabled={busy} value={secret} onChange={event => setSecret(event.target.value)} />
      </label>
      {publish && <label>{dataset ? 'Dataset license' : 'Model license'}
        <select required disabled={busy} value={license} onChange={event => { setLicense(event.target.value); setConfirmed(false); }}>
          <option value="">Choose the applicable license</option>
          {publishingLicenses.filter(item => !dataset || item.id !== 'unknown').map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
      </label>}
      {dataset && <>
        <p>Use an existing dataset repository. This updates the Forge training and validation files and the accompanying card. Held-out examples remain local.</p>
        <label className="checkline"><input type="checkbox" disabled={busy} checked={confirmed} onChange={event => setConfirmed(event.target.checked)} /> I can share these examples using this repository’s visibility</label>
      </>}
      {props.mode === 'publish' ? <>
        <label>Training data license<select disabled={busy} value={datasetLicense} onChange={event => { setDatasetLicense(event.target.value); setConfirmed(false); }}>
          {publishingLicenses.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></label>
        {(datasetLicense === 'unknown' || license === 'unknown') && <p className="notice">A license is unknown. Review the model and training data terms before publishing.</p>}
        {(datasetLicense === 'cc-by-nc-4.0' || license === 'cc-by-nc-4.0') && <p className="notice">The selected license includes a noncommercial restriction. Review how it applies to this model and its intended use.</p>}
        <p>Use an existing model repository. Forge uploads the selected checkpoint, an ONNX model, and a model card into its forge folder.</p>
        <label className="checkline"><input type="checkbox" disabled={busy} checked={confirmed} onChange={event => setConfirmed(event.target.checked)} /> Upload weights and class names using this repository’s visibility</label>
      </> : !publish && <p>Import a checkpoint previously published from Forge as a new local project.</p>}
      <button className="button primary" disabled={busy || (publish && (!confirmed || !secret.trim() || !license))}>{dataset ? 'Publish dataset' : publish ? 'Publish model' : 'Import model'}</button>
      {busy && <p className="muted" role="status">{dataset ? 'Preparing and uploading the dataset…' : publish ? 'Preparing and uploading the model…' : 'Downloading the model…'}</p>}
      {failure && <p className="negative" role="alert">{failure}</p>}
      {url && <p role="status"><a href={url} target="_blank" rel="noreferrer">Open published files on Hugging Face</a></p>}
    </form>
  </Modal>;
}
