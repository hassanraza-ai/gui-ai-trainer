import { useEffect, useRef, useState } from 'react';
import { download } from '../data/download';
import { formatBytes, type Project, type Run, type TrainConfig } from '../domain';
import { profileSettings, recommend, type Benchmark, type Device, type TensorStats } from '../ml/device';
import { projectModelInfo } from '../ml/spec';

export function DevicePanel({ project, run, mobile, busy, stats, apply }: {
  project: Project; run?: Run; mobile: boolean; busy: boolean; stats?: TensorStats; apply: (config: TrainConfig) => void;
}) {
  const device: Device = { threads: navigator.hardwareConcurrency || undefined,
    memoryGiB: (navigator as Navigator & { deviceMemory?: number }).deviceMemory, mobile, webgpu: 'gpu' in navigator };
  const [free, setFree] = useState<number>();
  const [result, setResult] = useState<Benchmark>();
  const [status, setStatus] = useState('');
  const worker = useRef<Worker | null>(null);
  const bytes = projectModelInfo(project).memory;
  const suggested = recommend(device, bytes);
  useEffect(() => {
    let live = true;
    navigator.storage?.estimate?.().then(({ quota, usage }) => {
      if (live && quota !== undefined && usage !== undefined) setFree(Math.max(0, quota - usage));
    }).catch(() => {});
    return () => { live = false; worker.current?.terminate(); };
  }, []);
  function stop(message: string) {
    worker.current?.terminate();
    worker.current = null;
    setStatus(message);
  }
  function benchmark() {
    if (worker.current) return stop('Benchmark stopped.');
    try {
      const probe = new Worker(new URL('../ml/device.worker.ts', import.meta.url), { type: 'module' });
      worker.current = probe;
      setStatus('Measuring CPU…');
      setResult(undefined);
      probe.onmessage = ({ data }: MessageEvent<Benchmark>) => { setResult(data); stop('Benchmark complete.'); };
      probe.onerror = () => stop('Benchmark unavailable in this browser.');
      probe.postMessage('start');
    } catch { stop('Benchmark unavailable in this browser.'); }
  }
  const last = run?.metrics.at(-1);
  const report = { device, availableStorageBytes: free, suggested, nextModelEstimateBytes: bytes,
    benchmark: result, execution: 'Single JS worker, 32 products of 64 × 64 matrices',
    selectedRun: run && { backend: run.backend, epoch: last?.epoch, samplesPerSecond: last?.samplesPerSecond, tensors: stats } };
  return <section className="panel padding form-stack">
    <div><h2>Device profile</h2><p className="muted">Suggested · {suggested} for the next run</p></div>
    <div className="row-actions">{(['Ultra Lite', 'Lite'] as const).map(profile => {
      const config = profileSettings(project.config, profile);
      return <button key={profile} className="button small" disabled={busy} onClick={() => apply(config)}
        title={`CPU · batch ${config.batchSize} · ${config.epochs} epochs`}>{profile}</button>;
    })}</div>
    <small>CPU and pause when hidden. Ultra Lite caps batch at 1 and epochs at 3. Lite caps them at 4 and 6. Undo restores prior settings. Large encoders still need memory.</small>
    {stats && <p role="status">{stats.estimated ? '≈ ' : ''}{formatBytes(stats.bytes)} tracked in {stats.count} tensors at the last epoch</p>}
    <details onToggle={event => { if (!event.currentTarget.open && worker.current) stop('Benchmark stopped.'); }}>
      <summary>Hardware and benchmark</summary>
      <div className="form-stack top-gap">
        <span>Logical processors · {device.threads ?? 'Unknown'}</span>
        <span>Approximate RAM · {device.memoryGiB ? device.memoryGiB + ' GiB' : 'Unknown'}</span>
        <span>WebGPU API · {device.webgpu ? 'Present, adapter untested' : 'Unavailable'}</span>
        <span>Browser storage left · {free === undefined ? 'Unknown' : formatBytes(free)}</span>
        <span>Next run estimate · {formatBytes(bytes)}</span>
        <small>Estimates exclude some browser and dataset overhead. Tensor allocations describe this worker only.</small>
        {free !== undefined && free < bytes && <p className="notice">Low storage headroom. Export important projects before checkpointing.</p>}
        <button className="button small" disabled={busy && !worker.current} onClick={benchmark}>{worker.current ? 'Stop benchmark' : 'Run CPU benchmark'}</button>
        <small>32 matrix products at 64 × 64 in one JavaScript worker. Compare runs on this device. Actual training speed varies.</small>
        <span role="status">{status} {result && `${result.elapsedMs.toFixed(1)} ms · ${result.megaOps.toFixed(0)} M operations/s`}</span>
        <button className="button small" onClick={() => download(JSON.stringify(report, null, 2), 'forge-device.json', 'application/json')}>Download device report</button>
      </div>
    </details>
  </section>;
}
