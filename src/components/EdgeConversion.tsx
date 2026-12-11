import { useState } from 'react';
import { Download } from 'lucide-react';
import { Modal } from '../App';
import { download, safeFilename } from '../data/download';
import { errorMessage, type Run } from '../domain';
import type { EdgeTarget } from '../bridge/edge';
import { getRunCheckpoint } from '../ml/session';

export function EdgeConversion({ run, projectName, close }: { run: Run; projectName: string; close: () => void }) {
  const [target, setTarget] = useState<EdgeTarget>('tflite');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function save(notebook: boolean) {
    setBusy(true);
    setError('');
    try {
      const { createEdgeJob, edgeNotebook } = await import('../bridge/edge');
      const name = safeFilename(projectName) + '-' + target;
      if (notebook) download(edgeNotebook(target), name + '.ipynb', 'application/x-ipynb+json');
      else download(await createEdgeJob(run, await getRunCheckpoint(run), target), name + '.forge-convert', 'application/zip');
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  return <Modal title="Convert for mobile" close={close}><div className="form-stack">
    <label>Export target<select disabled={busy} value={target} onChange={event => setTarget(event.target.value as EdgeTarget)}>
      <option value="tflite">TensorFlow Lite (.tflite)</option><option value="coreml">Core ML (.mlpackage)</option>
    </select></label>
    <p>Use the Compute Bridge notebook in Colab to convert this checkpoint. The package contains model weights and preprocessing files. The notebook opens a file chooser when you run it.</p>
    <div className="row-actions">
      <button className="button" disabled={busy} onClick={() => { void save(true); }}><Download size={15} /> Download conversion notebook</button>
      <button className="button primary" disabled={busy} onClick={() => { void save(false); }}><Download size={15} /> Download conversion package</button>
    </div>
    {busy && <p role="status">Preparing conversion files…</p>}
    {error && <p role="alert" className="negative">{error}</p>}
  </div></Modal>;
}
