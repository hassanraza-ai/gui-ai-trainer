import Papa from 'papaparse';
import { lazy, Suspense, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { ArrowRight, Camera, Database, Flag, FolderOpen, ImagePlus, Images, Link2, Mic, Plus, Search, Split as SplitIcon, Tags, Text, Trash2, Upload } from 'lucide-react';
import { Empty, Modal, type Log, type UpdateProject } from '../App';
import { errorMessage, isAudio, isDetection, isImage, isRegression, isSegmentation, isPose, isText, makeLabel, splitNames, type Augment, type BoxAnnotation, type Column, type Project, type Sample, type Split } from '../domain';
import {
  canvasBlob, datasetHealth, droppedFiles, expandImages, imageCanvas, importImages, parseJsonLinesTable, parseTable, readRow, seeded,
  similarImages, splitDataset, splitOptions, storeTable, type InputImage,
} from '../data/dataset';
import { templateDataset } from '../data/templates';
import { getAsset } from '../data/db';
import { audioAccept, importClips } from '../audio/clips';
import { AudioClip, Microphone } from './AudioClip';
import { AssetImage, CameraCapture, useObjectUrl } from './media';
import { TablePreprocessing } from './TablePreprocessing';
import { BoxEditor } from './BoxEditor';
import { DetectionDataset } from './DetectionDataset';
import { DatasetVersions } from './DatasetVersions';
import { RegionEditor } from './RegionEditor';
import { PoseEditor } from './PoseEditor';
import { landmarkNames, poseLimit } from '../pose/points';
import { withBoxes } from '../detection/boxes';
import { storeText, textFile, type TextExample } from '../text/examples';
import { textLimit } from '../text/format';

type StudioProps = { project: Project; update: UpdateProject; log: Log; next: () => void };
type PendingTable = { columns: Column[]; rows: string[][]; name: string };
const pageSize = 36;
const ExtensionImport = lazy(() => import('./ExtensionImport'));
const HubDataset = lazy(() => import('./HubDataset'));

function LabelPill({ name, color }: { name: string; color: string }) {
  return <span className="tag"><span style={{ backgroundColor: color }} />{name}</span>;
}

function PreviewTile({ blob }: { blob: Blob }) {
  const url = useObjectUrl(blob);
  return url ? <img src={url} alt="Augmented variation" /> : null;
}

function AugmentationPreview({ hash, aug }: { hash: string; aug: Augment }) {
  const [result, setResult] = useState<{ hash: string; aug: Augment; blobs: Blob[] }>();
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    async function prepare() {
      setError('');
      const original = await getAsset(hash);
      const blobs = [];
      for (let index = 0; index < 9; index++) {
        if (!active) return;
        blobs.push(await canvasBlob(await imageCanvas(original, 96, aug, seeded(index + 1))));
      }
      if (active) setResult({ hash, aug, blobs });
    }
    void prepare().catch(reason => { if (active) setError(errorMessage(reason)); });
    return () => { active = false; };
  }, [hash, aug]);
  if (error) return <p role="alert" className="negative">{error}</p>;
  if (result?.aug !== aug || result.hash !== hash) return <p className="muted" role="status">Preparing preview…</p>;
  return <div className="augmentation-preview">{result.blobs.map((blob, index) => <PreviewTile key={index} blob={blob} />)}</div>;
}

function DataSample({ sample, selectSample, selected, inspect, project }: {
  sample: Sample; selected: boolean; selectSample: () => void; inspect: () => void; project: Project;
}) {
  return <article className={selected ? 'sample-card selected' : 'sample-card'}>
    <button className="sample-media" onClick={inspect} aria-label={`Inspect ${sample.name}`}>
      {isImage(project.task) ? <AssetImage hash={sample.hash} alt={sample.name} /> : isAudio(project.task) ? <Mic size={26} /> : isText(project.task) ? <Text size={26} /> : <Database size={26} />}
    </button>
    <label className="sample-select"><input type="checkbox" checked={selected} onChange={selectSample} aria-label={`Select ${sample.name}`} /></label>
    <div className="sample-copy"><strong title={sample.name}>{sample.name}</strong><small>{sample.excluded ? 'Excluded' : splitNames[sample.split]}</small>
      <div className="tags">{project.labels.filter(label => sample.labels.includes(label.id)).map(label => <LabelPill key={label.id} {...label} />)}</div>
    </div>
  </article>;
}

function InspectSample({ project, sample, close, update, clipboard, copy, navigation }: {
  project: Project; sample: Sample; close: () => void; update: UpdateProject;
  clipboard?: BoxAnnotation[]; copy: (boxes: BoxAnnotation[]) => void;
  navigation?: { index: number; total: number; previous?: () => void; next?: () => void };
}) {
  const [row, setRow] = useState<string[]>();
  const [content, setContent] = useState('');
  const [readError, setReadError] = useState('');
  const image = isImage(project.task);
  const audio = isAudio(project.task);
  const text = isText(project.task);
  useEffect(() => {
    if (image || audio) return;
    let alive = true;
    const read = text ? getAsset(sample.hash).then(asset => asset.text()).then(value => { if (alive) setContent(value); }) :
      readRow(sample.hash).then(values => { if (alive) setRow(values); });
    void read.catch(error => { if (alive) setReadError(errorMessage(error)); });
    return () => { alive = false; };
  }, [image, audio, text, sample.hash]);
  function apply(changes: Partial<Sample>) {
    update(value => ({ ...value, samples: value.samples.map(item => item.id === sample.id ? { ...item, ...changes } : item) }));
  }
  return <Modal title={sample.name} close={close}><div className="form-stack">
    {navigation && navigation.total > 1 && <nav className="example-navigation" aria-label="Inspect examples">
      <button type="button" className="button small" disabled={!navigation.previous} onClick={navigation.previous}>Previous example</button>
      <span className="muted mono">{navigation.index + 1} / {navigation.total}</span>
      <button type="button" className="button small" disabled={!navigation.next} onClick={navigation.next}>Next example</button>
    </nav>}
    {isPose(project.task) ? <PoseEditor sample={sample} labels={project.labels} save={keypoints => {
      apply({ keypoints, labels: keypoints.map(point => point.labelId) });
    }} /> : isSegmentation(project.task) ? <RegionEditor sample={sample} labels={project.labels} save={regions => {
      apply({ regions, labels: [...new Set(regions.map(region => region.labelId))] });
    }} /> : isDetection(project.task) ? <BoxEditor sample={sample} labels={project.labels} clipboard={clipboard} copy={copy} save={boxes => {
      update(value => ({ ...value, samples: value.samples.map(item => item.id === sample.id ? withBoxes(item, boxes) : item) }));
    }} /> : image ? <AssetImage className="inspect-image" alt={sample.name} hash={sample.hash} /> : audio ? <AudioClip hash={sample.hash} visuals /> : text ? <p className="source-text">{content}</p> : row && <dl className="shortcuts">{project.columns.map((column, index) => <div key={column.name}><dt>{column.name}</dt><dd>{row[index]}</dd></div>)}</dl>}
    {readError && <p className="negative" role="alert">{readError}</p>}
    {sample.width && <p className="mono muted">{sample.width} × {sample.height} px</p>}
    {!isDetection(project.task) && !isSegmentation(project.task) && !isPose(project.task) && !isRegression(project.task) && <fieldset className="field"><legend>Labels</legend>
      {project.labels.map(label => <label className="checkline" key={label.id}><input type={project.task === 'image-multilabel' ? 'checkbox' : 'radio'} name="labels" checked={sample.labels.includes(label.id)} onChange={() => {
        const labels = project.task === 'image-multilabel' ? sample.labels.includes(label.id) ? sample.labels.filter(id => id !== label.id) : [...sample.labels, label.id] : [label.id];
        apply({ labels });
      }} />{label.name}</label>)}
      <button className="button small ghost" type="button" onClick={() => apply({ labels: [] })}>Clear label</button>
    </fieldset>}
    <label>Split<select value={sample.split} disabled={project.splitLocked && sample.split === 'test'} onChange={event => apply({ split: event.target.value as Split })}>
      {splitOptions.filter(split => !project.splitLocked || split !== 'test' || sample.split === 'test').map(split => <option key={split} value={split}>{splitNames[split]}</option>)}
    </select></label>
    <label className="checkline"><input type="checkbox" checked={Boolean(sample.excluded)} onChange={event => apply({ excluded: event.target.checked })} />Exclude from training and evaluation</label>
  </div></Modal>;
}

export default function DataStudio({ project, update, log, next }: StudioProps) {
  const image = isImage(project.task);
  const detection = isDetection(project.task);
  const segmentation = isSegmentation(project.task);
  const pose = isPose(project.task);
  const spatial = detection || segmentation || pose;
  const [boxes, copyBoxes] = useState<BoxAnnotation[]>();
  const audio = isAudio(project.task);
  const text = isText(project.task);
  const [textDraft, setTextDraft] = useState<string>();
  const [textLabel, setTextLabel] = useState('');
  const files = useRef<HTMLInputElement>(null);
  const folder = useRef<HTMLInputElement>(null);
  const library = useRef<HTMLElement>(null);
  const busyRef = useRef(false);
  const [busy, setBusy] = useState('');
  const [result, setResult] = useState('');
  const [issues, setIssues] = useState<string[]>([]);
  const [defaultLabel, setDefaultLabel] = useState('');
  const [labelName, setLabelName] = useState('');
  const [notice, setNotice] = useState('');
  const [recording, setRecording] = useState(false);
  const [camera, setCamera] = useState(false);
  const [urlDialog, setUrlDialog] = useState(false);
  const [extensionImport, setExtensionImport] = useState(false);
  const [hubDataset, setHubDataset] = useState(false);
  const [url, setUrl] = useState('');
  const [table, setTable] = useState<PendingTable>();
  const [target, setTarget] = useState('');
  const [preview, setPreview] = useState(false);
  const [nearOpen, setNearOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(1);
  const [filter, setFilter] = useState('all');
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [inspected, setInspected] = useState('');
  const [inspectionOrder, setInspectionOrder] = useState<string[]>([]);
  const [bulkLabel, setBulkLabel] = useState('');
  const [percent, setPercent] = useState({ train: 70, val: 15 });
  const [strategy, setStrategy] = useState<'stratified' | 'random' | 'grouped' | 'temporal'>('stratified');
  const health = useMemo(() => datasetHealth(project), [project]);
  const classSplits = useMemo(() => {
    const totals = new Map(project.labels.map(label => [label.id, { train: 0, val: 0, test: 0 }]));
    for (const sample of health.labeled) {
      for (const label of new Set(sample.labels)) {
        const counts = totals.get(label);
        if (counts) counts[sample.split]++;
      }
    }
    return totals;
  }, [project.labels, health]);
  const outliers = useMemo(() => new Set(health.unusual.map(item => item.id)), [health.unusual]);
  const pairs = useMemo(() => nearOpen ? similarImages(project.samples) : [], [nearOpen, project.samples]);
  const augmentSample = project.samples.find(sample => !sample.excluded);
  const sample = project.samples.find(item => item.id === inspected);
  const search = query.toLowerCase();
  const filtered = project.samples.filter(item => {
    const unlabeled = detection ? !item.boxes : segmentation ? !item.regions : pose ? !item.keypoints?.length : !item.labels.length;
    const inFilter = filter === 'all' || item.split === filter ||
      (filter === 'unlabeled' && unlabeled) || (filter === 'unusual' && outliers.has(item.id));
    return inFilter && (item.name.toLowerCase().includes(search) ||
      project.labels.some(label => item.labels.includes(label.id) && label.name.toLowerCase().includes(search)));
  });
  const inspectionIndex = inspectionOrder.indexOf(inspected);
  const neighbor = (offset: number) => {
    const id = inspectionOrder[inspectionIndex + offset];
    return id ? () => setInspected(id) : undefined;
  };

  function inspect(id: string, order = filtered.map(item => item.id)) {
    setInspectionOrder(order);
    setInspected(id);
  }

  const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const shownPage = Math.min(page, pages);
  const displayed = filtered.slice((shownPage - 1) * pageSize, shownPage * pageSize);

  async function runImport(action: () => Promise<void>, task = 'Reading files…') {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(task);
    setIssues([]);
    setResult('');
    try { await action(); }
    catch (error) { log(errorMessage(error), 'error'); }
    finally { busyRef.current = false; setBusy(''); }
  }

  async function media(entries: InputImage[], inspectAfterImport = false) {
    const progress = (index: number) => setBusy(`Importing ${index} / ${entries.length} examples…`);
    const data = audio ? await importClips(project, entries, defaultLabel, progress) : await importImages(project, spatial ? entries.map(entry => ({ ...entry, labels: [] })) : entries, defaultLabel, progress);
    if (data.items.length) update(value => ({
      ...value,
      labels: [...value.labels, ...data.labels.filter(label => !value.labels.some(existing => existing.id === label.id))],
      samples: [...value.samples, ...data.items.filter(item => !value.samples.some(existing => existing.hash === item.hash))],
    }));
    const message = `${data.items.length} imported · ${data.duplicates} duplicate${data.duplicates === 1 ? '' : 's'} skipped · ${data.errors.length} unreadable`;
    setIssues(data.errors);
    setResult(message);
    log(message);
    if (inspectAfterImport && data.items[0]) {
      inspect(data.items[0].id, [...project.samples, ...data.items].map(item => item.id));
    }
  }

  function importCameraFrames(blobs: Blob[]) {
    setCamera(false);
    const captureTime = Date.now();
    void runImport(() => media(blobs.map((blob, index) => ({
      name: blobs.length === 1 ? `camera-${captureTime}.png` : `camera-${captureTime}-${index + 1}.png`,
      blob,
    })), true));
  }

  async function importText(entries: TextExample[]) {
    const data = await storeText(project, entries, index => setBusy(`Importing ${index} / ${entries.length} examples…`));
    if (data.items.length) update(value => ({ ...value, labels: data.labels, samples: [...value.samples, ...data.items] }));
    const message = `${data.items.length} imported · ${data.duplicates} duplicates skipped · ${data.errors.length} invalid`;
    setIssues(data.errors);
    setResult(message);
    log(message);
  }

  async function importTextFiles(chosen: File[]) {
    const entries: TextExample[] = [];
    for (const file of chosen) {
      const records = await textFile(file, defaultLabel);
      if (entries.length + records.length + project.samples.length > 10_000) throw new Error('A text project can hold up to 10,000 examples.');
      entries.push(...records);
    }
    await importText(entries);
  }

  function reviewTable(parsed: ReturnType<typeof parseTable>, name: string) {
    if (project.columns.length && project.columns.map(column => column.name).join('\0') !== parsed.columns.map(column => column.name).join('\0')) {
      throw new Error('This file has different columns. Start a new project to import it.');
    }
    setTable({ ...parsed, name });
    setTarget(project.target || parsed.columns.at(-1)?.name || '');
  }

  function readParquet(file: File, columns: string[]) {
    const worker = new Worker(new URL('../data/parquet.worker.ts', import.meta.url), { type: 'module' });
    return new Promise<ReturnType<typeof parseTable>>((resolve, reject) => {
      function finish() {
        clearTimeout(timer);
        worker.terminate();
      }
      const timer = window.setTimeout(() => {
        finish();
        reject(new Error('Reading the Parquet file timed out. Try a smaller file.'));
      }, 30_000);
      worker.onmessage = (event: MessageEvent<{ table: ReturnType<typeof parseTable> } | { error: string }>) => {
        finish();
        if ('error' in event.data) reject(new Error(event.data.error));
        else resolve(event.data.table);
      };
      worker.onerror = () => {
        finish();
        reject(new Error('Forge could not read this Parquet file.'));
      };
      try { worker.postMessage({ file, columns }); }
      catch (error) { finish(); reject(error); }
    });
  }

  async function importTableFile(file: File) {
    if (file.size > 14 * 1024 ** 2) throw new Error('Choose a CSV, TSV, JSONL, or Parquet file under 14 MB.');
    const columns = project.columns.map(column => column.name);
    if (/\.parquet$/i.test(file.name)) {
      reviewTable(await readParquet(file, columns), file.name);
      return;
    }
    const source = await file.text();
    reviewTable(/\.jsonl$/i.test(file.name) ? parseJsonLinesTable(source, columns) : parseTable(source), file.name);
  }

  function onFiles(event: ChangeEvent<HTMLInputElement>) {
    const chosen = Array.from(event.target.files ?? []);
    event.target.value = '';
    if (!chosen.length) return;
    void runImport(async () => {
      if (image) await media(await expandImages(chosen));
      else if (audio) await media(chosen.map(blob => ({ blob, name: blob.name, path: blob.webkitRelativePath })));
      else if (text) await importTextFiles(chosen);
      else await importTableFile(chosen[0]);
    });
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    if (text) {
      const chosen = Array.from(event.dataTransfer.files);
      if (chosen.length) void runImport(() => importTextFiles(chosen));
      return;
    }
    if (audio) {
      const files = Array.from(event.dataTransfer.files);
      void runImport(() => media(files.map(blob => ({ blob, name: blob.name }))));
      return;
    }
    if (!image) {
      const file = event.dataTransfer.files[0];
      if (!file) return;
      void runImport(() => importTableFile(file));
      return;
    }
    const entries = droppedFiles(event.dataTransfer);
    void runImport(async () => media(await entries));
  }

  useEffect(() => {
    if (!image) return;
    const paste = (event: ClipboardEvent) => {
      if (event.target instanceof HTMLElement && event.target.matches('input, textarea, [contenteditable]')) return;
      const list = Array.from(event.clipboardData?.files ?? []).filter(file => file.type.startsWith('image/'));
      if (!list.length) return;
      event.preventDefault();
      void runImport(async () => media(list.map(file => ({ blob: file, name: file.name || 'Clipboard image' }))));
    };
    window.addEventListener('paste', paste);
    return () => window.removeEventListener('paste', paste);
  });

  function commitTable() {
    if (!table) return;
    const activeTable = table;
    setTable(undefined);
    void runImport(async () => {
      const columns = project.columns.length ? project.columns : activeTable.columns;
      const outcome = await storeTable(project, columns, activeTable.rows, target, activeTable.name, row => {
        if (row % 20 === 0) setBusy(`Importing ${row} / ${activeTable.rows.length} rows…`);
      });
      update(value => {
        const next = { ...value, columns, target, labels: outcome.labels, samples: [...value.samples, ...outcome.samples] };
        return { ...next, samples: project.samples.length ? next.samples : splitDataset(next, 0.7, 0.15) };
      });
      const count = outcome.samples.length;
      const message = `${count} row${count === 1 ? '' : 's'} imported · ${outcome.duplicates} duplicate${outcome.duplicates === 1 ? '' : 's'} · ${outcome.missing} missing or invalid targets`;
      setResult(message);
      log(message);
    });
  }

  function labelSamples(id: string) {
    if (!id || spatial) return;
    update(value => ({ ...value, samples: value.samples.map(item => selected.has(item.id) ? {
      ...item, labels: id === 'clear' ? [] : value.task === 'image-multilabel' ? [...new Set([...item.labels, id])] : [id],
    } : item) }));
    setBulkLabel('');
  }
  useEffect(() => {
    const key = (event: KeyboardEvent) => {
      if (!selected.size || event.ctrlKey || event.metaKey || event.altKey || sample || camera || recording || urlDialog || hubDataset || table) return;
      if (event.target instanceof HTMLElement && !event.target.matches('body, main, [type=checkbox]')) return;
      const label = project.labels[Number(event.key) - 1];
      if (label && /^[1-9]$/.test(event.key)) { event.stopImmediatePropagation(); labelSamples(label.id); }
    };
    window.addEventListener('keydown', key, true);
    return () => window.removeEventListener('keydown', key, true);
  });

  function modifySelected(change: (item: Sample) => Sample) {
    update(value => ({ ...value, samples: value.samples.map(item => selected.has(item.id) ? change(item) : item) }));
  }

  function addLabel() {
    const name = labelName.trim();
    if (!name) return;
    if (pose && project.labels.length >= poseLimit) { setNotice('A pose project supports up to 24 landmarks.'); return; }
    if (project.labels.some(item => item.name.toLocaleLowerCase() === name.toLocaleLowerCase())) { setNotice('That label already exists.'); return; }
    setNotice('');
    update(value => ({ ...value, labels: [...value.labels, makeLabel(name, value.labels.length)] }));
    setLabelName('');
  }

  function sampleData() {
    void runImport(async () => {
      const id = text ? 'topics' : audio ? 'tones' : image ? project.task === 'image-multilabel' ? 'badges' : 'shapes' : isRegression(project.task) ? 'energy' : 'flowers';
      const next = await templateDataset(project, id);
      update(value => ({ ...value, labels: next.labels, samples: next.samples, columns: next.columns, target: next.target }));
      setResult(`Added ${next.samples.length - project.samples.length} examples from the sample dataset.`);
      log('Sample dataset is ready.', 'success');
    }, 'Preparing sample data…');
  }

  return <div className="studio-grid">
    <div className="flow-stack">
      <section className="panel padding" onDragOver={event => event.preventDefault()} onDrop={onDrop}>
        <div className="section-title"><div><h2>Import examples</h2><p>{pose ? 'Import images of one subject. Add landmarks and place them on each image.' : segmentation ? 'Add images, create classes, then open an image to draw mask polygons.' : detection ? 'Add images, create classes, then open an image to draw boxes.' : image ? 'Drop images or folders here. Folder names become labels.' : audio ? 'Drop audio clips or import folders with one label per folder. Forge uses the first second of each clip.' : text ? 'Paste text, add TXT files, or import CSV, TSV or JSONL with text and label fields.' : 'Drop a CSV, TSV, JSONL, or Parquet file and choose the column to predict.'}</p></div><span className="tile-icon"><Upload size={19} /></span></div>
        <input type="file" ref={files} hidden multiple={image || audio || text} accept={audio ? audioAccept : image ? 'image/png,image/jpeg,image/webp,image/bmp,image/gif,.zip' : text ? '.txt,.csv,.tsv,.jsonl' : '.csv,.tsv,.jsonl,.parquet,text/csv'} onChange={onFiles} />
        <input type="file" ref={folder} hidden multiple {...{ webkitdirectory: '' }} onChange={onFiles} />
        <div className="row-actions">
          <button className="button primary" disabled={!!busy} onClick={() => files.current?.click()}><ImagePlus size={16} /> {audio ? 'Choose audio files' : image ? 'Choose files' : text ? 'Choose text files' : 'Choose table file'}</button>
          {text && <><button className="button" disabled={!!busy} onClick={() => { setTextLabel(defaultLabel); setTextDraft(''); }}><Plus size={16} /> Add text</button><button className="button" disabled={!!busy} onClick={() => folder.current?.click()}><FolderOpen size={16} /> Folder</button></>}
          {image && <><button className="button" disabled={!!busy} onClick={() => folder.current?.click()}><FolderOpen size={16} /> Folder</button>
            <button className="button" disabled={!!busy} onClick={() => setCamera(true)}><Camera size={16} /> Camera</button><button className="button" disabled={!!busy} onClick={() => setUrlDialog(true)}><Link2 size={16} /> URL</button></>}
          {audio && <><button className="button" disabled={!!busy} onClick={() => folder.current?.click()}><FolderOpen size={16} /> Folder</button><button className="button" disabled={!!busy} onClick={() => setRecording(true)}><Mic size={16} /> Microphone</button></>}
          {!image && !audio && !text && <button className="button" disabled={!!busy} onClick={() => setExtensionImport(true)}>Import with an extension</button>}
          {!image && !audio && <button className="button" disabled={!!busy} onClick={() => setHubDataset(true)}><Link2 size={16} /> Hugging Face dataset</button>}
          {!spatial && !project.samples.length && <button className="button ghost" disabled={!!busy} onClick={sampleData}>Use sample data</button>}
        </div>
        {!spatial && (image || audio || text) && project.labels.length > 0 && <label className="field top-gap">{text ? 'Label new TXT files' : audio ? 'Label new clips' : 'Label new images'}<select value={defaultLabel} onChange={event => setDefaultLabel(event.target.value)}><option value="">Infer from folder or leave unlabeled</option>{project.labels.map(label => <option key={label.id} value={label.name}>{label.name}</option>)}</select></label>}
        {(busy || result) && <p className="muted top-gap" role="status">{busy || result}</p>}
        {issues.length > 0 && <details className="top-gap"><summary>Review unreadable files</summary><ul className="issues">{issues.slice(0, 100).map((item, index) => <li key={index}>{item}</li>)}</ul></details>}
      </section>

      <section className="panel padding" ref={library}>
        <div className="section-title"><div><h2>{image ? 'Image library' : audio ? 'Audio library' : text ? 'Text library' : 'Dataset rows'}</h2><p>{project.samples.length} {project.samples.length === 1 ? 'example' : 'examples'}{detection && ` · ${project.samples.reduce((count, item) => count + (item.boxes?.length ?? 0), 0)} boxes`}{project.target && ` · Target: ${project.target}`}</p></div><button className="button small" onClick={next}>Model design <ArrowRight size={15} /></button></div>
        {!project.samples.length ? <Empty icon={<Images size={25} />} title="This dataset is empty" description={pose ? 'Import images of one subject to annotate landmarks.' : segmentation ? 'Import images to annotate regions.' : detection ? 'Import images or an annotated detection archive.' : image ? 'Import labeled folders or use the sample images to get started.' : audio ? 'Record or import labeled clips, or use the sample tones.' : text ? 'Add labeled text or use the sample topics.' : 'Import a table with features and a target you want to predict.'} /> : <>
          <div className="filters"><label className="search-field"><Search size={16} /><input aria-label="Search examples" placeholder="Search examples…" value={query} onChange={event => { setQuery(event.target.value); setPage(1); }} /></label>
            <select aria-label="Filter examples" value={filter} onChange={event => { setFilter(event.target.value); setPage(1); }}><option value="all">All examples</option>{splitOptions.map(split => <option key={split} value={split}>{splitNames[split]}</option>)}{!isRegression(project.task) && <option value="unlabeled">Unlabeled</option>}{image && <option value="unusual">Unusual image sizes</option>}</select>
            <button className="button small" onClick={() => setSelected(selected.size ? new Set() : new Set(displayed.map(item => item.id)))}>{selected.size ? 'Clear selection' : 'Select page'}</button>
          </div>
          {selected.size > 0 && <div className="bulk-actions row-actions">
            <small>{selected.size} selected</small>
            {!spatial && !isRegression(project.task) && <select aria-label="Assign selected label" value={bulkLabel} onChange={event => { setBulkLabel(event.target.value); labelSamples(event.target.value); }}><option value="">Assign label…</option>{project.labels.map(label => <option key={label.id} value={label.id}>{label.name}</option>)}<option value="clear">Clear labels</option></select>}
            <select aria-label="Move selected to split" value="" onChange={event => { const split = event.target.value as Split; if (split) modifySelected(item => project.splitLocked && item.split === 'test' ? item : { ...item, split }); }}><option value="">Move to…</option>{splitOptions.filter(split => split !== 'test' || !project.splitLocked).map(split => <option key={split} value={split}>{splitNames[split]}</option>)}</select>
            <button className="button small" onClick={() => modifySelected(item => ({ ...item, excluded: true }))}>Exclude</button>
            <button className="button small" onClick={() => modifySelected(item => ({ ...item, excluded: false }))}>Include</button>
            <button className="button small danger" onClick={() => { update(value => ({ ...value, samples: value.samples.filter(item => !selected.has(item.id)) })); setSelected(new Set()); }}><Trash2 size={14} /> Remove</button>
          </div>}
          {displayed.length ? <div className="sample-grid">{displayed.map(item => <DataSample key={item.id} sample={item} project={project} selected={selected.has(item.id)} inspect={() => inspect(item.id)} selectSample={() => setSelected(previous => {
            const next = new Set(previous);
            if (next.has(item.id)) next.delete(item.id); else next.add(item.id);
            return next;
          })} />)}</div> : <p className="muted top-gap">No examples match your filters.</p>}
          {pages > 1 && <div className="pagination row-actions"><button className="button small" disabled={shownPage <= 1} onClick={() => setPage(shownPage - 1)}>Previous</button><small>Page {shownPage} of {pages}</small><button className="button small" disabled={shownPage >= pages} onClick={() => setPage(shownPage + 1)}>Next</button></div>}
        </>}
      </section>

      {!image && !audio && !text && project.columns.length > 0 && <TablePreprocessing project={project} update={update} />}

      {image && !spatial && <section className="panel padding">
        <div className="section-title"><div><h2>Augmentation</h2><p>Random variations applied to training examples.</p></div><button className="button small" disabled={!augmentSample} onClick={() => setPreview(value => !value)}>{preview ? 'Hide preview' : 'Preview variations'}</button></div>
        <div className="field-grid">
          {(['flip', 'grayscale'] as const).map(key => <label className="checkline" key={key}><input type="checkbox" checked={project.augment[key]} onChange={event => update(value => ({ ...value, augment: { ...value.augment, [key]: event.target.checked } }))} /> {key === 'flip' ? 'Horizontal flip' : 'Random grayscale'}</label>)}
          {([{ key: 'rotate', label: 'Rotate (°)', max: 45, step: 1 }, { key: 'crop', label: 'Crop zoom', max: 0.7, step: 0.05 }, { key: 'jitter', label: 'Brightness jitter', max: 0.6, step: 0.05 }, { key: 'blur', label: 'Blur (px)', max: 3, step: 0.25 }] as const).map(({ key, label, max, step }) =>
            <label className="field" key={key}>{label} <input type="range" min={0} max={max} step={step} value={project.augment[key]} onChange={event => update(value => ({ ...value, augment: { ...value.augment, [key]: Number(event.target.value) } }))} /><span className="mono">{project.augment[key]}</span></label>)}
        </div>
        {preview && augmentSample && <AugmentationPreview hash={augmentSample.hash} aug={project.augment} />}
      </section>}
    </div>

    <aside className="flow-stack">
      {detection && <DetectionDataset project={project} update={update} log={log} />}
      {!isRegression(project.task) && <section className="panel padding">
        <div className="section-title"><h2>{pose ? 'Landmarks' : 'Labels'}</h2><Tags size={17} /></div>
        <div className="label-balance">{project.labels.map((label, index) => <div key={label.id}>
          <div className="balance-row"><LabelPill {...label} /><code>{health.counts[index]}</code></div>
          <div className="meter" role="meter" aria-label={label.name} aria-valuenow={health.counts[index]} aria-valuemin={0} aria-valuemax={Math.max(1, ...health.counts)}><span style={{ width: `${health.counts[index] / Math.max(1, ...health.counts) * 100}%`, backgroundColor: label.color }} /></div>
        </div>)}</div>
        {pose && !project.labels.length && <button className="button small top-gap" onClick={() => update(value => ({ ...value,
          labels: landmarkNames.map(makeLabel),
        }))}>Add body landmarks</button>}
        <form className="inline-form top-gap" onSubmit={event => { event.preventDefault(); addLabel(); }}><input aria-label="New label name" placeholder="New label…" maxLength={70} value={labelName} onChange={event => setLabelName(event.target.value)} /><button className="button" aria-label="Add label"><Plus size={16} /></button></form>
        {notice && <small role="status">{notice}</small>}
        {project.labels.length > 0 && <details className="top-gap"><summary>Edit labels</summary><div className="flow-stack top-gap">{project.labels.map(label => <div className="inline-form" key={label.id}>
          <input aria-label={`${label.name} label name`} defaultValue={label.name} key={label.name} maxLength={70} onBlur={event => {
            const name = event.target.value.trim();
            if (!name || project.labels.some(item => item.id !== label.id && item.name.toLowerCase() === name.toLowerCase())) { event.target.value = label.name; return; }
            if (name !== label.name) update(value => ({ ...value, labels: value.labels.map(item => item.id === label.id ? { ...item, name } : item) }));
          }} />
          <input type="color" aria-label={`${label.name} color`} value={label.color} onChange={event => update(value => ({ ...value, labels: value.labels.map(item => item.id === label.id ? { ...item, color: event.target.value } : item) }))} />
          <button className="icon-button" aria-label={`Remove ${label.name} label`} onClick={() => update(value => ({ ...value, labels: value.labels.filter(item => item.id !== label.id), samples: value.samples.map(item => item.boxes ? withBoxes(item, item.boxes.filter(box => box.labelId !== label.id)) : { ...item, labels: item.labels.filter(id => id !== label.id), regions: item.regions?.filter(region => region.labelId !== label.id), keypoints: item.keypoints?.filter(point => point.labelId !== label.id) }) }))}><Trash2 size={15} /></button>
        </div>)}</div></details>}
      </section>}
      <section className="panel padding">
        <div className="section-title"><h2>Dataset splits</h2><SplitIcon size={17} /></div>
        <div className="split-counts">{splitOptions.map(split => <div key={split}><strong>{health.split[split]}</strong><small>{splitNames[split]}</small></div>)}</div>
        {project.labels.length > 0 && <details className="top-gap"><summary>{pose ? 'Counts by landmark' : 'Counts by label'}</summary>
          <div className="table-wrap"><table aria-label="Labeled examples by split"><thead><tr>
            <th scope="col">{pose ? 'Landmark' : 'Label'}</th>{splitOptions.map(split => <th scope="col" key={split}>{splitNames[split]}</th>)}
          </tr></thead><tbody>{project.labels.map(label => <tr key={label.id}>
            <th scope="row">{label.name}</th>{splitOptions.map(split => <td key={split}>{classSplits.get(label.id)?.[split] ?? 0}</td>)}
          </tr>)}</tbody></table></div>
        </details>}
        <div className="form-stack top-gap">
          <label>Split strategy<select value={strategy} onChange={event => setStrategy(event.target.value as typeof strategy)}>
            <option value="stratified">Stratified</option><option value="random">Random</option><option value="grouped">Grouped by source folder</option><option value="temporal">Import order</option>
          </select></label>
          <div className="field-grid">
            <label className="field">Train %<input type="number" min={1} max={99} value={percent.train} onChange={event => setPercent(value => ({ ...value, train: Number(event.target.value) }))} /></label>
            <label className="field">Validation %<input type="number" min={0} max={99} value={percent.val} onChange={event => setPercent(value => ({ ...value, val: Number(event.target.value) }))} /></label>
          </div>
          <label className="checkline"><input type="checkbox" checked={project.splitLocked} onChange={event => update(value => ({ ...value, splitLocked: event.target.checked }))} /> Lock current test set</label>
          <button className="button" disabled={!project.samples.length || percent.train < 1 || percent.val < 0 || percent.train + percent.val > 100} onClick={() => update(value => ({ ...value, samples: splitDataset(value, percent.train / 100, percent.val / 100, strategy) }))}>Apply splits</button>
        </div>
      </section>
      <section className="panel padding">
        <div className="section-title"><h2>Dataset health</h2><Flag size={17} /></div>
        <ul className="health-list">
          <li><span>Unlabeled</span><strong>{health.unlabeled}</strong></li>
          {image && <li>{health.unusual.length ? <button className="text-button" onClick={() => {
            setFilter('unusual');
            setQuery('');
            setPage(1);
            library.current?.scrollIntoView({ block: 'start' });
          }}>Review unusual image sizes</button> : <span>Unusual image sizes</span>}<strong>{health.unusual.length}</strong></li>}
          <li><span>Exact split leaks</span><strong>{health.exactLeaks}</strong></li>
          <li><span>Class balance</span><strong className={health.imbalanced ? 'negative' : ''}>{health.imbalanced ? 'Imbalanced' : 'OK'}</strong></li>
        </ul>
        {image && <button className="button small top-gap" disabled={!project.samples.length} onClick={() => setNearOpen(true)}>Check near-duplicates</button>}
      </section>
      <DatasetVersions project={project} update={update} log={log} />
    </aside>
    {sample && <InspectSample key={sample.id} project={project} sample={sample} close={() => setInspected('')} update={update} clipboard={boxes} copy={copyBoxes}
      navigation={{ index: inspectionIndex, total: inspectionOrder.length, previous: neighbor(-1), next: neighbor(1) }} />}
    {textDraft !== undefined && <Modal title="Add text example" close={() => setTextDraft(undefined)}><form className="form-stack" onSubmit={event => {
      event.preventDefault();
      setTextDraft(undefined);
      void runImport(() => importText([{ text: textDraft, label: textLabel }]));
    }}><label>Text<textarea autoFocus required rows={5} maxLength={textLimit} value={textDraft} onChange={event => setTextDraft(event.target.value)} /></label>
      <label>Label<input required maxLength={180} value={textLabel} onChange={event => setTextLabel(event.target.value)} /></label>
      <button className="button primary" disabled={!textDraft.trim() || !textLabel.trim()}>Save example</button>
    </form></Modal>}
    {hubDataset && <Suspense fallback={<p role="status">Opening dataset import…</p>}>
      <HubDataset text={text} close={() => setHubDataset(false)} accept={(columns, rows, name) => {
        setHubDataset(false);
        void runImport(async () => {
          if (text) await importText(rows.map(([text, label]) => ({ text, label, group: name })));
          else reviewTable(parseTable(Papa.unparse([columns, ...rows])), name);
        });
      }} />
    </Suspense>}
    {extensionImport && <Suspense fallback={<p role="status">Opening extension import…</p>}>
      <ExtensionImport close={() => setExtensionImport(false)} pick={(id, file) => {
        setExtensionImport(false);
        void runImport(async () => {
          const { importWithExtension } = await import('../data/extensions');
          reviewTable(parseTable(await importWithExtension(id, file)), file.name);
        });
      }} />
    </Suspense>}
    {table && <Modal title="Configure table import" close={() => setTable(undefined)}><div className="form-stack">
      <p className="muted">{table.rows.length} rows across {table.columns.length} columns. Choose the value the model should predict.</p>
      <label>Target column<select value={target} disabled={!!project.samples.length} onChange={event => setTarget(event.target.value)}>{table.columns.map(column => <option key={column.name} value={column.name} disabled={isRegression(project.task) && column.kind !== 'number'}>{column.name} ({column.kind})</option>)}</select></label>
      <button className="button primary" disabled={!target || (isRegression(project.task) && table.columns.find(column => column.name === target)?.kind !== 'number')} onClick={commitTable}>Import rows</button>
    </div></Modal>}
    {recording && <Modal title="Record an audio example" close={() => setRecording(false)}><Microphone capture={blob => {
      setRecording(false);
      void runImport(() => media([{ blob, name: `microphone-${Date.now()}.wav` }]));
    }} /></Modal>}
    {camera && <Modal title="Capture examples" close={() => setCamera(false)}>
      <CameraCapture capture={blob => importCameraFrames([blob])} captureBurst={importCameraFrames} />
    </Modal>}
    {urlDialog && <Modal title="Import image URL" close={() => setUrlDialog(false)}><form className="form-stack" onSubmit={event => {
      event.preventDefault();
      setUrlDialog(false);
      void runImport(async () => {
        const requested = new URL(url);
        if (requested.protocol !== 'https:' && requested.protocol !== 'http:') throw new Error('Use an HTTP or HTTPS image URL.');
        const response = await fetch(requested, { credentials: 'omit', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(12_000) });
        if (!response.ok) throw new Error('The image server refused this request. Download the image and import it from disk.');
        if (Number(response.headers.get('content-length')) > 18 * 1024 ** 2) throw new Error('The image exceeds the 18 MB import limit.');
        await media([{ name: requested.pathname.split('/').at(-1) || 'Remote image', blob: await response.blob() }]);
      });
    }}><label>Image URL<input type="url" required autoFocus value={url} placeholder="https://…" onChange={event => setUrl(event.target.value)} /></label><p className="muted">Forge downloads the image directly from its host.</p><button type="submit" className="button primary">Import image</button></form></Modal>}
    {nearOpen && <Modal title="Possible near-duplicates" close={() => setNearOpen(false)}><div className="flow-stack">
      <p className="muted">Review visually similar images with different labels or splits. Pairs can be legitimate variations.</p>
      {!pairs.length && <p role="status">No matching pairs found.</p>}
      {pairs.map(([a, b]) => <div className="form-stack" key={`${a.id}-${b.id}`}>
        <small>{[a.split !== b.split && 'Different splits', [...a.labels].sort().join() !== [...b.labels].sort().join() && 'Different labels'].filter(Boolean).join(' · ')}</small>
        <div className="duplicate-pair">{[a, b].map(item => <div className="form-stack" key={item.id}>
          <button className="button ghost" onClick={() => { setNearOpen(false); inspect(item.id, [a.id, b.id]); }}>
            <AssetImage hash={item.hash} alt="" /><span>{item.name} · {splitNames[item.split]}</span>
          </button>
          <button className="button small" aria-label={`Exclude ${item.name}`} onClick={() =>
            update(value => ({ ...value, samples: value.samples.map(sample => sample.id === item.id ? { ...sample, excluded: true } : sample) }))}>Exclude</button>
        </div>)}</div>
      </div>)}
    </div></Modal>}
  </div>;
}
