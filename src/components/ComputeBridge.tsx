import { lazy, Suspense, useRef, useState } from 'react';
import { zipSync } from 'fflate';
import { ArrowDownToLine, ExternalLink, Upload } from 'lucide-react';
import { Modal, type Log, type UpdateProject } from '../App';
import { bridgeDataset, createJob } from '../bridge/jobs';
import { colabNotebook, kaggleNotebook } from '../bridge/notebook';
import { importResult } from '../bridge/results';
import { download, safeFilename } from '../data/download';
import { errorMessage, formatBytes, type Project } from '../domain';

const ManagedCompute = lazy(() => import('./ManagedCompute'));

export default function ComputeBridge({ project, update, log, close }: {
  project: Project; update: UpdateProject; log: Log; close: () => void;
}) {
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [provider, setProvider] = useState<'colab' | 'kaggle' | 'managed'>('colab');
  const [managedBusy, setManagedBusy] = useState(false);
  const [acknowledged, setAcknowledged] = useState(false);
  const loader = useRef<HTMLInputElement>(null);
  const lock = useRef(false);
  const dataset = bridgeDataset(project);
  const basename = safeFilename(project.name);
  const kaggle = provider === 'kaggle';
  const managed = provider === 'managed';
  const jobName = `${basename}.forge-job`;
  const archiveName = `${basename}-kaggle-input.zip`;

  async function perform(message: string, action: () => Promise<void>) {
    if (lock.current) return;
    lock.current = true;
    setBusy(message);
    setError('');
    setNotice('');
    try { await action(); }
    catch (cause) { setError(errorMessage(cause)); }
    finally { lock.current = false; setBusy(''); }
  }

  function pack() {
    if (!acknowledged) return;
    void perform('Preparing the Compute Bridge package…', async () => {
      const result = await createJob(project, setBusy);
      if (kaggle) {
        download(new Uint8Array(zipSync({ [jobName]: result }, { level: 0 })), archiveName, 'application/zip');
        setNotice('Training package saved. Upload the ZIP as a private Kaggle dataset and attach it with Add Input.');
      } else {
        download(result, jobName, 'application/zip');
        setNotice('Training package saved. Upload it from the notebook when the upload cell opens a chooser.');
      }
    });
  }

  async function restore(file: Blob) {
    const run = await importResult(file, project);
    update(value => ({ ...value, runs: [run, ...value.runs.filter(previous => previous.id !== run.id)] }), false);
    log('Imported a Compute Bridge run.', 'success');
    close();
  }

  return <Modal title="Compute Bridge" close={() => { if (!busy && !managedBusy) close(); }}>
    <div className="form-stack">
      <label>Notebook runtime<select aria-label="Notebook runtime" value={provider} disabled={Boolean(busy) || managedBusy} onChange={event => setProvider(event.target.value as typeof provider)}>
        <option value="colab">Google Colab</option><option value="kaggle">Kaggle</option><option value="managed">Hugging Face Jobs</option>
      </select></label>
      {!managed && <p className="muted">{kaggle ? 'Upload the training package as a private Kaggle dataset and attach it to the notebook. Download the result from Kaggle’s notebook output.' : 'Train this project on a CPU or GPU in Google Colab. The notebook opens a file chooser to upload the training package to the runtime.'}</p>}
      <dl className="shortcuts">
        <div><dt>Training examples</dt><dd>{dataset.train}</dd></div>
        <div><dt>Validation examples</dt><dd>{dataset.validation}</dd></div>
        <div><dt>Test examples kept on this device</dt><dd>{dataset.withheld}</dd></div>
        <div><dt>Dataset size</dt><dd>{formatBytes(dataset.bytes)}</dd></div>
      </dl>
      {managed ? <Suspense fallback={<p role="status">Opening managed compute…</p>}>
        <ManagedCompute project={project} trainCount={dataset.train} onImport={restore} setLocked={setManagedBusy} />
      </Suspense> : <>
      <div className="row-actions">
        <button type="button" className="button" disabled={Boolean(busy)} onClick={() => download(kaggle ? kaggleNotebook(jobName, archiveName) : colabNotebook(), `${basename}-${provider}.ipynb`, 'application/json')}><ArrowDownToLine size={16} /> Download notebook</button>
        <a className="button ghost" href={kaggle ? 'https://www.kaggle.com/code' : 'https://colab.research.google.com/'} target="_blank" rel="noreferrer">Open {kaggle ? 'Kaggle' : 'Colab'} <ExternalLink size={15} /></a>
      </div>
      <label className="checkline"><input type="checkbox" checked={acknowledged} disabled={Boolean(busy)} onChange={event => setAcknowledged(event.target.checked)} /> I understand the training package contains my training and validation examples.</label>
      <div className="row-actions">
        <button type="button" className="button primary" disabled={Boolean(busy) || !acknowledged || dataset.train < 2} onClick={pack}><ArrowDownToLine size={16} /> Download training package</button>
        <input type="file" hidden ref={loader} accept=".forge-result,.zip,application/zip" onChange={event => {
          const file = event.target.files?.[0];
          event.target.value = '';
          if (file) void perform('Reading the returned training run…', () => restore(file));
        }} />
        <button type="button" className="button" disabled={Boolean(busy)} onClick={() => loader.current?.click()}><Upload size={16} /> Import training result</button>
      </div>
      </>}
      {(busy || notice) && <p className="muted" role="status">{busy || notice}</p>}
      {error && <p className="negative" role="alert">{error}</p>}
    </div>
  </Modal>;
}
