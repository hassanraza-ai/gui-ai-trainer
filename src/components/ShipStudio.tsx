import { lazy, Suspense, useState } from 'react';
import { ArrowDownToLine, ArrowRight, Box, Code2, Copy, FileArchive, FileText, Link2, Package, Workflow } from 'lucide-react';
import { Empty, Modal, type Log, type UpdateProject } from '../App';
import { download, safeFilename } from '../data/download';
import { errorMessage, type Project } from '../domain';
import { getRunCheckpoint } from '../ml/session';
import { requiresCustomTransform } from '../ml/spec';
import type { ExportType } from '../ml/exports';
import { ParityCheck } from './ParityCheck';
import { EdgeConversion } from './EdgeConversion';

const ExtensionExport = lazy(() => import('./ExtensionExport'));
const GitHubDialog = lazy(() => import('./GitHubDialog').then(module => ({ default: module.GitHubDialog })));
const HubDialog = lazy(() => import('./HubDialog').then(module => ({ default: module.HubDialog })));

const formats = [
  { type: 'onnx', title: 'ONNX', description: 'Portable model for ONNX Runtime and other compatible runtimes.', icon: Workflow },
  { type: 'tfjs', title: 'TensorFlow.js', description: 'Layers model, binary weights and preprocessing manifest.', icon: Box },
  { type: 'pytorch', title: 'PyTorch', description: 'Python inference code, safetensors weights and manifest.', icon: Code2 },
  { type: 'card', title: 'Model card', description: 'Evaluation, data provenance and limitations in Markdown.', icon: FileText },
  { type: 'repro', title: 'Reproducibility bundle', description: 'Training settings, metrics, checkpoint details and model card.', icon: Package },
] as const;

export default function ShipStudio({ project, update, log, train }: { project: Project; update: UpdateProject; log: Log; train: () => void }) {
  const [selected, setSelected] = useState('');
  const [edge, setEdge] = useState(false);
  const [extension, setExtension] = useState(false);
  const [hub, setHub] = useState<'model' | 'dataset'>();
  const [github, setGitHub] = useState(false);
  const [busy, setBusy] = useState('');
  const [link, setLink] = useState('');
  const [copied, setCopied] = useState(false);
  const runs = project.runs.filter(run => run.checkpoint !== undefined);
  const run = runs.find(item => item.id === selected) ?? runs[0];
  const name = safeFilename(project.name);
  const requiresCode = run && requiresCustomTransform(run);

  async function action(start: string, apply: () => Promise<void>) {
    if (busy) return;
    setBusy(start);
    try { await apply(); }
    catch (error) { log(errorMessage(error), 'error'); }
    finally { setBusy(''); }
  }

  async function save(type: ExportType) {
    if (!run) return;
    await action('Preparing model export…', async () => {
      const { exportModel, extensions } = await import('../ml/exports');
      const checkpoint = await getRunCheckpoint(run);
      const artifact = await exportModel(type, project, run, checkpoint);
      download(artifact, `${name}${extensions[type]}`, type === 'card' ? 'text/markdown' : 'application/octet-stream');
      if (type === 'tfjs' || type === 'onnx' || type === 'pytorch') update(value => ({ ...value, shipped: true }), false);
      log(`Exported ${formats.find(format => format.type === type)?.title}.`, 'success');
    });
  }

  async function backup() {
    await action('Preparing project backup…', async () => {
      const { exportBundle } = await import('../data/bundle');
      const bundle = await exportBundle(project, setBusy);
      download(bundle, `${name}.forja`, 'application/zip');
      log('Project backup exported.', 'success');
    });
  }

  return <div className="studio-grid">
    <div className="flow-stack">
      {run ? <section className="panel padding">
        <div className="section-title"><div><h2>Export a model</h2><p>Files use the selected run’s best available checkpoint.</p></div></div>
        {requiresCode && <p className="muted top-gap">This run requires a custom table transform. The project backup includes the code. Apply the transform before running separate ONNX or TensorFlow.js weights.</p>}
        <div className="export-grid">{formats.map(({ type, title, description, icon: Icon }) =>
          <article key={type} className="export-card"><span className="tile-icon"><Icon size={18} /></span><h3>{title}</h3><p>{type === 'onnx' && run.preprocess?.kind === 'text' ? 'Classifier head with a 384-feature MiniLM embedding input.' : description}</p>
            <button className={`button ${type === 'onnx' ? 'primary' : ''}`} disabled={Boolean(busy) || (requiresCode && type === 'pytorch')} onClick={() => { void save(type); }}><ArrowDownToLine size={16} /> Download {title}</button>
          </article>)}</div>
        <div className="row-actions top-gap">
          <button className="button" disabled={requiresCode} onClick={() => setEdge(true)}><Workflow size={16} /> Convert for mobile</button>
          <button className="button" disabled={Boolean(busy)} onClick={() => setExtension(true)}>Export with an extension</button>
        </div>
      </section> : <Empty icon={<Box size={25} />} title="Train a model to export weights" description="You can back up this project or share its settings at any time." action={<button className="button primary" onClick={train}>Open Training <ArrowRight size={16} /></button>} />}
      <section className="panel padding">
        <div className="section-title"><div><h2>Share this project</h2><p>Download a full backup or share the pipeline settings as a link.</p></div></div>
        <div className="row-actions">
          <button className="button" disabled={Boolean(busy)} onClick={() => { void backup(); }}><FileArchive size={16} /> Download project (.forja)</button>
          <button className="button" disabled={Boolean(busy)} onClick={() => { void action('Building recipe link…', async () => {
            const { recipeLink } = await import('../data/bundle');
            setLink(recipeLink(project)); setCopied(false);
          }); }}><Link2 size={16} /> Share recipe</button>
        </div>
        {run && <button className="button top-gap" disabled={Boolean(busy) || requiresCode} onClick={() => {
          void action('Preparing static demo…', async () => {
            const [{ staticDemo }, exports, checkpoint] = await Promise.all([import('../ml/demo'), import('../ml/exports'), getRunCheckpoint(run)]);
            const files = exports.tfFiles(run, checkpoint);
            const spatial = ['detection', 'segmentation', 'pose'].includes(run.preprocess?.kind ?? '');
            const onnx = run.model.backbone || spatial ? await exports.completeOnnx(run, checkpoint) : undefined;
            const textFiles = run.preprocess?.kind === 'text' ? await exports.textBrowserFiles() : {};
            download(await staticDemo({ ...project, labels: run.labels }, { ...files, ...exports.backboneNotices(run), ...textFiles }, onnx), `${name}-playground.zip`, 'application/zip');
            log('Static playground exported.', 'success');
          });
        }}><Package size={16} /> Download static playground</button>}
        {run && <button className="button top-gap" disabled={Boolean(busy) || requiresCode} onClick={() => {
          void action('Preparing Gradio demo…', async () => {
            const [{ gradioDemo }, checkpoint] = await Promise.all([import('../ml/gradio'), getRunCheckpoint(run)]);
            download(await gradioDemo(project, run, checkpoint), `${name}-gradio.zip`, 'application/zip');
            log('Gradio demo exported.', 'success');
          });
        }}><Package size={16} /> Download Gradio demo</button>}
        {run && project.assignment && <button className="button top-gap" disabled={Boolean(busy)} onClick={() => {
          void action('Preparing classroom result…', async () => {
            if (run.datasetHash !== project.assignment?.datasetHash || run.config.seed !== project.assignment.seed) {
              throw new Error('Train a run using the assignment dataset and seed before submitting results.');
            }
            const { exportModel } = await import('../ml/exports');
            download(await exportModel('repro', project, run, await getRunCheckpoint(run)), `${name}-classroom-result.zip`, 'application/zip');
            log('Classroom result exported.', 'success');
          });
        }}><Package size={16} /> Download classroom result</button>}
        {run && <button className="button top-gap" disabled={Boolean(busy)} onClick={() => setHub('model')}><Link2 size={16} /> Publish to Hugging Face</button>}
        {project.samples.length > 0 && ['text-classification', 'tabular-classification', 'tabular-regression'].includes(project.task) &&
          <button className="button top-gap" disabled={Boolean(busy)} onClick={() => setHub('dataset')}><Link2 size={16} /> Publish dataset to Hugging Face</button>}
        <button className="button top-gap" disabled={Boolean(busy)} onClick={() => setGitHub(true)}><Workflow size={16} /> Publish a GitHub experiment</button>
        {busy && <p className="muted top-gap" role="status">{busy}</p>}
      </section>
    </div>
    <aside className="flow-stack">
      <section className="panel padding form-stack"><h2>Checkpoint</h2>
        {run ? <><label>Export run<select value={run.id} onChange={event => setSelected(event.target.value)} disabled={Boolean(busy)}>{runs.map(item => <option key={item.id} value={item.id}>{item.name} · Epoch {item.bestEpoch ?? item.checkpoint}</option>)}</select></label>
          <small>{run.model.name} · {run.backend?.toUpperCase() ?? 'Backend unknown'}</small></> : <p className="muted">No checkpoint is available yet.</p>}
      </section>
      {run && <ParityCheck key={run.id + "/" + (run.bestEpoch || run.checkpoint)} run={run} />}
      <section className="panel padding"><h2>What gets shared</h2><dl className="shortcuts top-gap">
        <div><dt>Model export</dt><dd>Learned weights</dd></div><div><dt>Project backup</dt><dd>Data and runs</dd></div><div><dt>Recipe link</dt><dd>Settings and label names</dd></div>
      </dl></section>
    </aside>
    {github && <Suspense fallback={<p role="status">Opening GitHub publishing…</p>}>
      <GitHubDialog project={project} close={() => setGitHub(false)} />
    </Suspense>}
    {hub === 'model' && run && <Suspense fallback={<p role="status">Opening Hugging Face publishing…</p>}>
      <HubDialog mode="publish" project={project} run={run} close={() => setHub(undefined)} />
    </Suspense>}
    {hub === 'dataset' && <Suspense fallback={<p role="status">Opening Hugging Face dataset publishing…</p>}>
      <HubDialog mode="publish-dataset" project={project} close={() => setHub(undefined)} />
    </Suspense>}
    {extension && run && <Suspense fallback={<p role="status">Opening extension export…</p>}>
      <ExtensionExport close={() => setExtension(false)} confirm={id => {
        setExtension(false);
        void action('Running extension exporter…', async () => {
          const { exportWithExtension } = await import('../data/extensions');
          const report = await exportWithExtension(id, project, run);
          download(report.output, `${name}-${safeFilename(report.name)}${report.suffix}`, 'text/plain;charset=utf-8');
          log(`Exported ${report.name}.`, 'success');
        });
      }} />
    </Suspense>}
    {edge && run && <EdgeConversion run={run} projectName={project.name} close={() => setEdge(false)} />}
    {link && <Modal title="Share recipe" close={() => setLink('')}><div className="form-stack">
      <p className="muted">Anyone with this link can load the model architecture, training settings, and label names.</p>
      <label>Recipe link<input type="text" readOnly value={link} onFocus={event => event.target.select()} /></label>
      <button className="button primary" onClick={() => { void navigator.clipboard.writeText(link).then(() => setCopied(true)).catch(() => log('Select and copy the recipe link from the field.', 'error')); }}><Copy size={16} /> {copied ? 'Copied' : 'Copy link'}</button>
    </div></Modal>}
  </div>;
}
