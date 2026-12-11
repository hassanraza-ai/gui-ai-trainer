import { useRef, useState } from 'react';
import { Download, Upload } from 'lucide-react';
import type { Log, UpdateProject } from '../App';
import { download, safeFilename } from '../data/download';
import { errorMessage, type Project } from '../domain';
import type { DetectionFormat } from '../detection/dataset';

export function DetectionDataset({ project, update, log }: { project: Project; update: UpdateProject; log: Log }) {
  const [format, setFormat] = useState<DetectionFormat>('coco');
  const [status, setStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const [issues, setIssues] = useState<string[]>([]);
  const input = useRef<HTMLInputElement>(null);
  const running = useRef(false);

  async function run(file?: File) {
    if (running.current) return;
    running.current = true;
    setBusy(true);
    setStatus(file ? 'Reading dataset archive…' : 'Packing the annotated dataset…');
    setIssues([]);
    try {
      const dataset = await import('../detection/dataset');
      if (file) {
        const value = await dataset.importDetection(project, file, format, count => setStatus(`Read ${count} images…`));
        if (value.items.length) update(previous => ({ ...previous, labels: value.labels, samples: [...previous.samples, ...value.items] }));
        setIssues(value.errors);
        log(`Imported ${value.items.length} reviewed images. Skipped ${value.duplicates} duplicates and ${value.errors.length} invalid images.`, 'success');
        setStatus(`${value.items.length} images imported · ${value.duplicates} duplicates · ${value.errors.length} invalid`);
      } else {
        download(await dataset.exportDetection(project, format), `${safeFilename(project.name)}-${format}.zip`, 'application/zip');
        setStatus('Dataset archive downloaded.');
      }
    } catch (error) {
      setIssues([errorMessage(error)]);
      setStatus('');
    } finally { running.current = false; setBusy(false); }
  }

  return <section className="panel padding form-stack" aria-label="Detection dataset formats">
    <h2>Detection dataset formats</h2>
    <label>Annotation format<select value={format} disabled={busy} onChange={event => setFormat(event.target.value as DetectionFormat)}>
      <option value="coco">COCO</option><option value="yolo">YOLO</option><option value="voc">Pascal VOC</option>
    </select></label>
    <input ref={input} hidden type="file" accept=".zip,application/zip" onChange={event => {
      const file = event.target.files?.[0];
      event.target.value = '';
      if (file) void run(file);
    }} />
    <div className="row-actions">
      <button className="button" disabled={busy} onClick={() => input.current?.click()}><Upload size={15} /> Import annotated ZIP</button>
      <button className="button" disabled={busy || !project.samples.some(sample => sample.boxes && !sample.excluded)} onClick={() => { void run(); }}><Download size={15} /> Export annotated ZIP</button>
    </div>
    <small>Include images and annotations in the ZIP. Exports include reviewed images, background examples, and their split assignments.</small>
    {status && <p role="status" className="muted">{status}</p>}
    {issues.length > 0 && <ul className="issues" role="alert">{issues.slice(0, 12).map((item, index) => <li key={index}>{item}</li>)}</ul>}
  </section>;
}
