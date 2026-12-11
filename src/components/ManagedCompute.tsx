import { useEffect, useRef, useState } from 'react';
import { managedHardware, managedResult, managedStatus, pastManagedJob, stopManagedJob, submitManagedJob, type ManagedHardware, type ManagedJob } from '../bridge/managed';
import { errorMessage, type Project } from '../domain';
import { NumberField } from './ModelBuilder';

const dollars = new Intl.NumberFormat(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 4 });

export default function ManagedCompute({ project, trainCount, onImport, setLocked }: {
  project: Project; trainCount: number; onImport: (result: Blob) => Promise<void>; setLocked: (value: boolean) => void;
}) {
  const [token, setToken] = useState('');
  const [hardware, setHardware] = useState<ManagedHardware[]>([]);
  const [selected, setSelected] = useState('cpu-basic');
  const [minutes, setMinutes] = useState(30);
  const [consent, setConsent] = useState(false);
  const [job, setJob] = useState<ManagedJob>();
  const [busy, setBusy] = useState('');
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [confirmCancel, setConfirmCancel] = useState(false);
  const controller = useRef<AbortController>(null);
  const choice = hardware.find(item => item.name === selected) ?? hardware[0];

  useEffect(() => {
    let open = true;
    void managedHardware().then(items => { if (open) setHardware(items); }).catch(() => {
      if (open) setError('Could not load current Hugging Face hardware and pricing.');
    });
    void pastManagedJob(project.id).then(value => { if (open) setJob(value); });
    return () => { open = false; controller.current?.abort(); };
  }, [project.id]);

  async function run(message: string, action: (signal: AbortSignal) => Promise<void>) {
    if (controller.current) return;
    const abort = new AbortController();
    controller.current = abort;
    setLocked(true);
    setBusy(message);
    setError('');
    try { await action(abort.signal); }
    catch (cause) {
      const secret = token.trim();
      setError(secret ? errorMessage(cause).replaceAll(secret, '[token]') : errorMessage(cause));
      const saved = await pastManagedJob(project.id);
      if (saved) setJob(saved);
    } finally { controller.current = null; setLocked(false); setBusy(''); }
  }

  const canManage = Boolean(job && token.trim() && !busy);
  return <section className="form-stack" aria-label="Hugging Face Jobs">
    <p>Forge uploads the training and validation examples to a new private dataset in your Hugging Face account. The worker saves its result there. Hugging Face bills the selected hardware to your account.</p>
    <label>Hugging Face token<input type="password" autoComplete="off" value={token} disabled={!!busy} onChange={event => setToken(event.target.value)} /></label>
    <label>Hardware<select aria-label="Hardware" value={choice?.name ?? ''} disabled={!!busy || !hardware.length} onChange={event => setSelected(event.target.value)}>
      {hardware.map(item => <option key={item.name} value={item.name}>{item.prettyName} · {dollars.format(item.unitCostUSD)} / {item.unitLabel}</option>)}
    </select></label>
    <NumberField label="Runtime limit (minutes)" value={minutes} min={5} max={120} update={setMinutes} />
    {choice && /^(h|hour|hours)$/i.test(choice.unitLabel) && <small>Hardware estimate at the full runtime limit {dollars.format(choice.unitCostUSD * minutes / 60)}.</small>}
    <label className="checkline"><input type="checkbox" checked={consent} disabled={!!busy} onChange={event => setConsent(event.target.checked)} /> Upload this data and start a billable job.</label>
    <button className="button primary" disabled={!!busy || !token.trim() || !consent || !choice || trainCount < 2} onClick={() => {
      if (!choice) return;
      setConsent(false);
      setConfirmCancel(false);
      void run('Preparing managed job…', async signal => {
        const created = await submitManagedJob({ project, token, hardware: choice, minutes, progress: setBusy, signal });
        setJob(created);
        setStatus('Training job submitted.');
      });
    }}>Start managed job</button>
    {job && <div className="form-stack">
      <div className="row-actions">
        {job.jobId && <a href={`https://huggingface.co/jobs/${encodeURIComponent(job.namespace)}/${encodeURIComponent(job.jobId)}`} target="_blank" rel="noreferrer">View job and logs</a>}
        <a href={`https://huggingface.co/datasets/${job.repository}`} target="_blank" rel="noreferrer">Open private job dataset</a>
      </div>
      <div className="row-actions">
        <button className="button" disabled={!canManage || !job.jobId} onClick={() => { void run('Checking job status…', async signal => {
          const current = await managedStatus(job, token, signal);
          setStatus(current.stage);
        }); }}>Refresh status</button>
        <button className="button" disabled={!canManage} onClick={() => { void run('Downloading training result…', async signal => {
          await onImport(await managedResult(job, token, signal));
        }); }}>Import managed result</button>
        <button className="button" disabled={!canManage || !job.jobId} onClick={() => {
          if (!confirmCancel) { setConfirmCancel(true); return; }
          setConfirmCancel(false);
          void run('Canceling managed job…', async signal => {
            await stopManagedJob(job, token, signal);
            setStatus('Cancellation requested.');
          });
        }}>{confirmCancel ? 'Confirm cancellation' : 'Cancel managed job'}</button>
      </div>
    </div>}
    {(busy || status) && <small role="status">{busy || status}</small>}
    {error && <p className="negative" role="alert">{error}</p>}
  </section>;
}
