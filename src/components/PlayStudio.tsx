import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Camera, Check, FileImage, FlaskConical, Maximize, Mic, Minimize, Play, Plus, ScanLine, Trash2, Upload } from 'lucide-react';
import { Empty, Modal, type Log, type UpdateProject } from '../App';
import { getAsset, type Checkpoint } from '../data/db';
import { audioAccept, canonicalClip, importClips } from '../audio/clips';
import { AudioClip, Microphone } from './AudioClip';
import { GradCamOverlay } from './GradCamOverlay';
import { DetectedObjects } from './DetectedObjects';
import { DemoRecording } from './DemoRecording';
import { MaskOverlay } from './MaskOverlay';
import { encodedImage, importImages, readRow } from '../data/dataset';
import { errorMessage, isRegression, type Project, type Run, type TestCase, uid } from '../domain';
import { argmax, pickedLabels, rank } from '../ml/metrics';
import { rowValues } from '../ml/preprocess';
import { askWorker, getRunCheckpoint, newModelWorker } from '../ml/session';
import type { Heatmap, WorkerResponse } from '../ml/protocol';
import { CameraCapture, useObjectUrl } from './media';
import { cleanText, textLimit } from '../text/format';

import { PoseOverlay } from './PoseOverlay';

type Input = Blob | Record<string, string>;
type Result = Extract<WorkerResponse, { type: 'prediction' }>;
type TestOutcome = { label: string; passed: boolean };
type TestResults = {
  current: string;
  baseline?: string;
  outcomes: Record<string, TestOutcome>;
  baselineOutcomes: Record<string, TestOutcome>;
};

const checkpointKey = (run?: Run) => run ? `${run.id}/${run.bestEpoch ?? run.checkpoint}` : undefined;
const sortedLabels = (value: string) => value.split(',').map(part => part.trim().toLowerCase()).sort().join(',');

function asLabel(run: Run, values: number[]) {
  if (isRegression(run.task)) return values[0].toFixed(3);
  if (run.task === 'image-multilabel') return pickedLabels(values).map(index => run.labels[index].name).join(', ');
  return run.labels[argmax(values)]?.name ?? '';
}

export default function PlayStudio({ project, update, log, next, train }: { project: Project; update: UpdateProject; log: Log; next: () => void; train: () => void }) {
  const runs = project.runs.filter(run => run.checkpoint !== undefined && run.preprocess);
  const [runId, setRunId] = useState('');
  const run = runs.find(item => item.id === runId) ?? runs[0];
  const imagePrep = run?.preprocess?.kind === 'image' ? run.preprocess : undefined;
  const detection = run?.preprocess?.kind === 'detection';
  const segmentation = run?.preprocess?.kind === 'segmentation';
  const pose = run?.preprocess?.kind === 'pose';
  const spatial = detection || segmentation || pose;
  const image = Boolean(imagePrep || spatial);
  const audio = run?.preprocess?.kind === 'audio';
  const text = run?.preprocess?.kind === 'text';
  const keyword = run?.task === 'keyword-spotting';
  const prep = run?.preprocess?.kind === 'table' ? run.preprocess : undefined;
  const [input, setInput] = useState<Input>();
  const [row, setRow] = useState<Record<string, string>>({});
  const [draft, setDraft] = useState('');
  const [name, setName] = useState('');
  const [result, setResult] = useState<Result>();
  const [explanation, setExplanation] = useState<{ map: Heatmap; label: string; runId: string; epoch: number }>();
  const [explaining, setExplaining] = useState(false);
  const [microphone, setMicrophone] = useState(false);
  const [threshold, setThreshold] = useState(0.75);
  const [showMask, setShowMask] = useState(true);
  const [boxThreshold, setBoxThreshold] = useState(0.25);
  const [timeline, setTimeline] = useState<string[]>([]);
  const [camera, setCamera] = useState(false);
  const [demo, setDemo] = useState(false);
  const [working, setWorking] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testsCompleted, setTestsCompleted] = useState(0);
  const [save, setSave] = useState(false);
  const [expected, setExpected] = useState('');
  const [testBaselineId, setTestBaselineId] = useState('');
  const [testResults, setTestResults] = useState<TestResults>();
  const [tolerance, setTolerance] = useState(1);
  const [localError, setLocalError] = useState('');
  const [adding, setAdding] = useState(false);
  const [fps, setFps] = useState<number>();
  const fpsAt = useRef(0);
  const pending = useRef<{
    id: number; resolve: (result: Result) => void; reject: (error: Error) => void; timer: number;
  } | null>(null);
  const sequence = useRef(0);
  const worker = useRef<Worker | null>(null);
  const cache = useRef<Checkpoint | null>(null);
  const liveBusy = useRef(false);
  const file = useRef<HTMLInputElement>(null);
  const imageUrl = useObjectUrl(image && input instanceof Blob ? input : undefined);
  const runsAvailable = run?.id;
  const checkpointEpoch = run?.bestEpoch ?? run?.checkpoint;
  const testBaselines = runs.filter(item => item.id !== run?.id && item.task === run?.task && item.preprocess?.kind === run?.preprocess?.kind);
  const testBaseline = testBaselines.find(item => item.id === testBaselineId);
  const results = testResults?.current === checkpointKey(run) &&
    testResults?.baseline === checkpointKey(testBaseline) ? testResults : undefined;
  const heat = explanation?.runId === run?.id && explanation?.epoch === checkpointEpoch ? explanation : undefined;
  const canExplain = imagePrep && !imagePrep.backbone && !run?.model.backbone &&
    run?.model.layers.some(layer => !layer.disabled && (layer.type === 'conv' || layer.type === 'depthwise'));

  function finishError(error: Error) {
    const request = pending.current;
    if (!request) return;
    window.clearTimeout(request.timer);
    pending.current = null;
    request.reject(error);
  }
  useEffect(() => {
    return () => {
      worker.current?.terminate();
      worker.current = null;
      cache.current = null;
      finishError(new DOMException('Prediction canceled.', 'AbortError'));
    };
  }, [runsAvailable, checkpointEpoch]);

  async function predict(values: Input, current: Run, explainClass?: number) {
    if (!cache.current || cache.current.runId !== current.id || cache.current.epoch !== (current.bestEpoch ?? current.checkpoint)) cache.current = await getRunCheckpoint(current);
    if (!worker.current) {
      const instance = newModelWorker();
      worker.current = instance;
      instance.onmessage = (event: MessageEvent<WorkerResponse>) => {
        const outcome = event.data;
        const request = pending.current;
        if (!request) return;
        if (outcome.type === 'error') {
          if (outcome.id === undefined || outcome.id === request.id) finishError(new Error(outcome.message));
        } else if (outcome.type === 'prediction' && outcome.id === request.id) {
          window.clearTimeout(request.timer);
          pending.current = null;
          request.resolve(outcome);
        }
      };
      instance.onerror = event => {
        instance.terminate();
        worker.current = null;
        finishError(new Error(event.message || 'The inference worker stopped.'));
      };
    }
    if (pending.current) throw new Error('A prediction is already in progress.');
    const id = ++sequence.current;
    return new Promise<Result>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        worker.current?.terminate();
        worker.current = null;
        finishError(new Error('Prediction timed out. Try a smaller image or another backend.'));
      }, 25_000);
      pending.current = { id, resolve, reject, timer };
      askWorker(worker.current!, { type: 'predict', id, run: current, input: values, checkpoint: cache.current!, explainClass });
    });
  }

  async function useInput(values: Input, title: string, frame = false) {
    if (!run || liveBusy.current || testing) return;
    liveBusy.current = true;
    if (!frame) setWorking(true);
    setLocalError('');
    setExplanation(undefined);
    try {
      const normalized = values instanceof Blob ? (text ? new Blob([cleanText(await values.text())], { type: 'text/plain' }) : audio ? await canonicalClip(values) : await encodedImage(values)) : values;
      setInput(normalized);
      setName(title);
      const outcome = await predict(normalized, run);
      setResult(outcome);
      if (audio) {
        const confidence = Math.max(...outcome.values);
        setTimeline(previous => [...previous.slice(-5), keyword && confidence < threshold ? 'No keyword' : asLabel(run, outcome.values)]);
      }
      if (project.guided && !project.played) update(value => ({ ...value, played: true }), false);
      if (frame) {
        const now = performance.now();
        setFps(fpsAt.current ? 1000 / (now - fpsAt.current) : undefined);
        fpsAt.current = now;
      } else { setFps(undefined); fpsAt.current = 0; }
    } catch (error) {
      if ((error as Error).name !== 'AbortError') {
        setResult(undefined);
        setLocalError(errorMessage(error));
      }
    } finally { setWorking(false); liveBusy.current = false; }
  }

  async function toggleExplanation() {
    if (heat) { setExplanation(undefined); return; }
    if (!run || !result || !(input instanceof Blob) || !canExplain || liveBusy.current) return;
    const index = argmax(result.values);
    liveBusy.current = true;
    setExplaining(true);
    setLocalError('');
    try {
      const outcome = await predict(input, run, index);
      if (outcome.heatmap && cache.current) setExplanation({ map: outcome.heatmap, label: run.labels[index].name, runId: run.id, epoch: cache.current.epoch });
    } catch (error) {
      if ((error as Error).name !== 'AbortError') setLocalError(errorMessage(error));
    } finally { liveBusy.current = false; setExplaining(false); }
  }

  async function tryExample() {
    if (!run || testing || working) return;
    const sample = project.samples.find(item => item.split === 'test' && !item.excluded) ?? project.samples.find(item => !item.excluded);
    if (!sample) return;
    setCamera(false);
    setMicrophone(false);
    try {
      if (image || audio || text) {
        const asset = await getAsset(sample.hash);
        if (text) setDraft(await asset.text());
        await useInput(asset, sample.name);
      }
      else {
        const values = rowValues(project, await readRow(sample.hash));
        setRow(values);
        await useInput(values, sample.name);
      }
    } catch (error) { setLocalError(errorMessage(error)); }
  }

  async function addExample() {
    if (!(input instanceof Blob) || !run || !result || adding) return;
    setAdding(true);
    try {
      const chosen = asLabel(run, result.values).split(', ').filter(Boolean);
      if (!chosen.length) throw new Error('The model found no labels to prefill. Use the Data tab to label this image.');
      const outcome = audio
        ? await importClips(project, [{ name: name || 'Play clip.wav', blob: input, label: chosen[0] }], '')
        : await importImages(project, [{ name: name || 'Play capture.png', blob: input, labels: chosen }], '');
      if (!outcome.items.length) throw new Error(outcome.duplicates ? 'This example is already in the dataset.' : outcome.errors[0]);
      update(value => ({ ...value, labels: outcome.labels, samples: [...value.samples, ...outcome.items] }));
      log('Added the labeled example to the training split.', 'success');
    } catch (error) { setLocalError(errorMessage(error)); }
    finally { setAdding(false); }
  }

  async function saveTest() {
    if (!input || !run || !expected.trim()) return;
    setSave(false);
    try {
      const test: TestCase = { id: uid(), name, expected: expected.trim() };
      if (input instanceof Blob) {
        const { putAsset } = await import('../data/db');
        test.hash = await putAsset(input);
        test.mime = input.type;
      } else test.row = project.columns.map(column => input[column.name] ?? '');
      update(value => ({ ...value, tests: [...value.tests, test] }));
      log('Saved an example for regression testing.', 'success');
    } catch (error) { setLocalError(errorMessage(error)); }
  }

  async function testAll() {
    if (!run || liveBusy.current || testing) return;
    liveBusy.current = true;
    setTesting(true);
    setCamera(false);
    setMicrophone(false);
    setLocalError('');
    setTestResults(undefined);
    setTestsCompleted(0);
    let completed = 0;
    const current = checkpointKey(run)!;
    const baseline = checkpointKey(testBaseline);
    const total = project.tests.length * (baseline ? 2 : 1);
    async function runTests(checkpoint: Run) {
      const results: Record<string, TestOutcome> = {};
      for (const item of project.tests) {
        const input = item.hash ? await getAsset(item.hash) : rowValues(project, item.row ?? []);
        const outcome = await predict(input, checkpoint);
        const label = asLabel(checkpoint, outcome.values);
        const passed = isRegression(checkpoint.task)
          ? Math.abs(outcome.values[0] - Number(item.expected)) <= tolerance
          : sortedLabels(label) === sortedLabels(item.expected);
        results[item.id] = { label, passed };
        completed++;
        if (completed % 5 === 0 || completed === total) setTestsCompleted(completed);
      }
      return results;
    }
    try {
      const outcomes = await runTests(run);
      if (testBaseline) setTestResults({ current, baseline, outcomes, baselineOutcomes: {} });
      const baselineOutcomes = testBaseline ? await runTests(testBaseline) : {};
      setTestResults({ current, baseline, outcomes, baselineOutcomes });
    } catch (error) { setLocalError(errorMessage(error)); }
    finally { liveBusy.current = false; setTesting(false); }
  }

  if (!run) return <Empty icon={<ScanLine size={27} />} title="Train a model to try it live" description="After the first checkpoint, you can upload an example or use a camera." action={<button className="button primary" onClick={train}>Open Training <ArrowRight size={16} /></button>} />;
  const regression = isRegression(run.task);
  const shownBoxes = result?.objects?.filter(box => box.score >= boxThreshold) ?? [];
  const leaders = result && !regression && !spatial ? rank(result.values).slice(0, 3) : [];

  return <div className={demo ? 'studio-grid play-studio demo-play' : 'studio-grid play-studio'}>
    <div className="flow-stack">
      <section className="panel padding">
        <div className="section-title"><div><h2>{demo ? project.name : 'Model input'}</h2><p>{image ? 'Upload an image, try an example or use your camera.' : audio ? 'Upload a clip, try an example, or listen through your microphone.' : text ? 'Enter text or try an example. MiniLM uses the first 126 WordPieces.' : 'Enter feature values and see what the model predicts.'}</p></div>
          <button className="button small" onClick={() => setDemo(value => !value)}>{demo ? <Minimize size={15} /> : <Maximize size={15} />}{demo ? 'Exit demo' : 'Demo mode'}</button></div>
        {demo && <DemoRecording name={project.name} />}
        {image ? <>
          <input type="file" hidden ref={file} accept="image/jpeg,image/png,image/webp,image/gif,image/bmp" onChange={event => {
            const chosen = event.target.files?.[0];
            event.target.value = '';
            if (chosen) { setCamera(false); void useInput(chosen, chosen.name); }
          }} />
          <div className="row-actions">
            <button className="button primary" disabled={working || testing || explaining} onClick={() => file.current?.click()}><Upload size={16} /> Upload image</button>
            <button className="button" disabled={working || testing || explaining} onClick={() => { setExplanation(undefined); setCamera(value => !value); }}><Camera size={16} /> {camera ? 'Close camera' : 'Open camera'}</button>
            <button className="button" disabled={working || testing || explaining || !project.samples.length} onClick={() => { void tryExample(); }}>Try an example</button>
            {canExplain && !camera && <button className="button" disabled={!result || working || testing || explaining} aria-pressed={Boolean(heat)} onClick={() => { void toggleExplanation(); }}>
              {explaining ? 'Running Grad-CAM…' : heat ? 'Hide Grad-CAM' : 'Show Grad-CAM'}
            </button>}
          </div>
          <div className="play-drop top-gap" onDragOver={event => event.preventDefault()} onDrop={event => {
            event.preventDefault();
            const chosen = event.dataTransfer.files[0];
            if (chosen) { setCamera(false); void useInput(chosen, chosen.name); }
          }}>
            {camera && spatial && <CameraCapture continuous capture={blob => { void useInput(blob, 'Camera frame', true); }} />}
            {camera && !spatial ? <CameraCapture continuous capture={blob => { void useInput(blob, 'Camera frame', true); }} /> :
              spatial && imageUrl ? <div className="detection-frame"><img src={imageUrl} alt={name} />
                {pose && result && <PoseOverlay labels={run.labels} points={result.values} label="Predicted pose landmarks" />}
                {detection && <DetectedObjects labels={run.labels} predicted={shownBoxes} />}
                {segmentation && showMask && result?.mask && <MaskOverlay mask={result.mask} labels={run.labels} />}
              </div> :
              heat && imagePrep && input instanceof Blob ? <GradCamOverlay image={input} size={imagePrep.size} map={heat.map} label={heat.label} /> :
                imageUrl ? <img src={imageUrl} alt={name} /> : <Empty icon={<FileImage size={25} />} title="Drop your image here" description="JPEG, PNG, WebP, GIF and BMP are supported." />}
          </div>
          {segmentation && <label className="checkline top-gap"><input type="checkbox" checked={showMask} onChange={event => setShowMask(event.target.checked)} /> Show segmentation mask</label>}
          {detection && <label className="field top-gap">Detection confidence · {Math.round(boxThreshold * 100)}%<input type="range" min="0.05" max="0.95" step="0.05" value={boxThreshold} onChange={event => setBoxThreshold(Number(event.target.value))} /></label>}
        </> : audio ? <div className="flow-stack" onDragOver={event => event.preventDefault()} onDrop={event => {
          event.preventDefault();
          const chosen = event.dataTransfer.files[0];
          if (chosen) { setMicrophone(false); void useInput(chosen, chosen.name); }
        }}>
          <input type="file" hidden ref={file} accept={audioAccept} onChange={event => {
            const chosen = event.target.files?.[0];
            event.target.value = '';
            if (chosen) { setMicrophone(false); void useInput(chosen, chosen.name); }
          }} />
          <div className="row-actions">
            <button className="button primary" disabled={working || testing} onClick={() => file.current?.click()}><Upload size={16} /> Upload audio</button>
            <button className="button" disabled={working || testing} onClick={() => setMicrophone(value => !value)}><Mic size={16} /> {microphone ? 'Close microphone' : 'Open microphone'}</button>
            <button className="button" disabled={working || testing || !project.samples.length} onClick={() => { void tryExample(); }}>Try an example</button>
          </div>
          {microphone && <Microphone live capture={(blob, level) => {
            if (keyword && level < 0.008) { setResult(undefined); setTimeline(previous => [...previous.slice(-5), 'Quiet']); return; }
            void useInput(blob, 'Live audio.wav', true);
          }} />}
          {keyword && <label className="field">Keyword threshold · {(threshold * 100).toFixed(0)}% <input type="range" min="0.3" max="0.95" step="0.05" value={threshold} onChange={event => setThreshold(Number(event.target.value))} /></label>}
          {input instanceof Blob && (!microphone || !fps) && <AudioClip blob={input} visuals />}
          {!!timeline.length && <div className="row-actions" aria-label="Recent audio predictions">{timeline.map((value, index) => <span className="tag" key={index}>{value}</span>)}</div>}
        </div> : text ? <form className="form-stack" onSubmit={event => {
          event.preventDefault();
          void useInput(new Blob([draft], { type: 'text/plain' }), draft.trim().replace(/\s+/g, ' ').slice(0, 78));
        }}>
          <label>Text to classify<textarea required rows={6} maxLength={textLimit} value={draft} onChange={event => setDraft(event.target.value)} /></label>
          <div className="row-actions"><button className="button primary" disabled={working || testing || !draft.trim()}><Play size={16} /> Predict</button><button className="button" type="button" disabled={working || testing || !project.samples.length} onClick={() => { void tryExample(); }}>Try an example</button></div>
        </form> : <form className="form-stack" onSubmit={event => { event.preventDefault(); void useInput(row, 'Manual input'); }}>
          <div className="feature-form">{prep?.features.map(feature => <label className="field" key={feature.name}>{feature.name}
            {feature.kind === 'number' ? <input type="number" step="any" placeholder={String(feature.mean.toFixed(2))} value={row[feature.name] ?? ''} onChange={event => setRow(value => ({ ...value, [feature.name]: event.target.value }))} /> :
              <select value={row[feature.name] ?? ''} onChange={event => setRow(value => ({ ...value, [feature.name]: event.target.value }))}>
                <option value="">Unknown / missing</option>{row[feature.name] && !feature.values.includes(row[feature.name]) && <option value={row[feature.name]}>{row[feature.name]} (unknown)</option>}{feature.values.map(item => <option value={item} key={item}>{item}</option>)}</select>}
          </label>)}</div>
          <div className="row-actions"><button className="button primary" disabled={working || testing}><Play size={16} /> Predict</button><button className="button" type="button" disabled={working || testing || !project.samples.length} onClick={() => { void tryExample(); }}>Try an example</button></div>
        </form>}
        {localError && <p className="negative top-gap" role="alert">{localError}</p>}
        {working && <p className="muted top-gap" role="status">Running prediction…</p>}
      </section>
      {!demo && !spatial && <section className="panel padding">
        <div className="section-title"><div><h2>Saved test cases</h2><p>Check whether a checkpoint still predicts the expected outputs.</p></div><button className="button" disabled={!project.tests.length || working || testing} onClick={() => { void testAll(); }}><FlaskConical size={16} /> {testing ? 'Running tests…' : 'Run all'}</button></div>
        {testing && <progress className="training-progress" aria-label="Test predictions completed" value={testsCompleted} max={project.tests.length * (testBaseline ? 2 : 1)} />}
        {testBaselines.length > 0 && <label className="field top-gap">Compare tests with<select disabled={testing} value={testBaseline?.id ?? ''} onChange={event => {
          setTestBaselineId(event.target.value);
          setTestResults(undefined);
        }}>
          <option value="">Run selected checkpoint</option>
          {testBaselines.map(item => <option value={item.id} key={item.id}>{item.name} · Epoch {item.bestEpoch ?? item.checkpoint}</option>)}
        </select></label>}
        {regression && <label className="field top-gap">Numeric tolerance<input type="number" min={0} step="any" value={tolerance} disabled={testing} onChange={event => {
          setTolerance(Math.max(0, Number(event.target.value)));
          setTestResults(undefined);
        }} /></label>}
        {!project.tests.length ? <p className="muted">Try an example and save it as a test case.</p> :
          <div className="test-list">{project.tests.map(item => {
            const current = results?.outcomes[item.id];
            const baseline = results?.baselineOutcomes[item.id];
            const change = current && baseline && (current.passed !== baseline.passed ? current.passed ? 'Fixed' : 'Regression' :
              sortedLabels(current.label) !== sortedLabels(baseline.label) ? 'Output changed' : 'Same output');
            return <div className="project-row" key={item.id}><div><strong>{item.name}</strong>
              <p className="muted">Expected {item.expected}{current && ` · Returned ${current.label || 'no labels'}`}</p>
              {baseline && <p className="muted">{testBaseline?.name} returned {baseline.label || 'no labels'} · {baseline.passed ? 'Pass' : 'Fail'}</p>}
            </div>
            <div className="row-actions">{current && <span className={current.passed ? 'tag positive' : 'tag negative'}>{current.passed ? 'Pass' : 'Fail'}</span>}
              {change && <span className="tag">{change}</span>}
              <button className="icon-button" aria-label={`Remove ${item.name} test`} disabled={testing} onClick={() => update(value => ({ ...value, tests: value.tests.filter(test => test.id !== item.id) }))}><Trash2 size={16} /></button></div>
          </div>;
          })}</div>}
      </section>}
    </div>
    <aside className="flow-stack">
      <section className="panel padding form-stack">
        <h2>Prediction</h2>
        {result ? <div className="prediction-output">
          {pose ? <ul className="health-list" aria-label="Predicted landmark coordinates">
            {run.labels.map((landmark, index) => <li key={landmark.id}><span>{landmark.name}</span>
              <code>{(100 * result.values[2 * index]).toFixed(1)}%, {(100 * result.values[2 * index + 1]).toFixed(1)}%</code></li>)}
          </ul> : segmentation ? <ul className="health-list" aria-label="Predicted mask coverage">
            {['Background', ...run.labels.map(label => label.name)].map((label, index) => {
              const values = result.mask ?? [];
              const portion = values.length ? values.filter(value => value === index).length / values.length : 0;
              return <li key={index}><span>{label}</span><strong>{(100 * portion).toFixed(1)}%</strong></li>;
            })}
          </ul> : detection ? <><p role="status">{shownBoxes.length} {shownBoxes.length === 1 ? 'object' : 'objects'} detected</p><ul className="health-list">{shownBoxes.slice(0, 20).map((box, index) =>
            <li key={index}><span>{run.labels[box.label].name}</span><strong>{(100 * box.score).toFixed(1)}%</strong></li>)}</ul></> : regression ? <strong className="pred-number mono" aria-label="Predicted value">{asLabel(run, result.values)}</strong> :
            leaders.map(({ index, value }) => <div className="confidence" key={index}>
              <div className="balance-row"><strong>{run.labels[index]?.name}</strong><code>{(100 * value).toFixed(1)}%</code></div>
              <div className="meter" role="meter" aria-label={`${run.labels[index]?.name} confidence`} aria-valuenow={Math.round(100 * value)} aria-valuemin={0} aria-valuemax={100}><span style={{ width: `${100 * value}%`, background: run.labels[index]?.color }} /></div>
            </div>)}
          <p className="muted mono">{result.milliseconds.toFixed(0)} ms · {result.backend.toUpperCase()}{fps !== undefined ? ` · ${fps.toFixed(1)} ${audio ? 'clips/s' : 'FPS'}` : ''}</p>
        </div> : <p className="muted">Choose an input to see the model’s prediction.</p>}
        {!demo && !spatial && <div className="row-actions">
          <button className="button small" disabled={!result || working || testing} onClick={() => { setExpected(result ? asLabel(run, result.values) : ''); setSave(true); }}><Check size={15} /> Save as test</button>
          {(image || audio) && <button className="button small" disabled={!result || working || testing || adding} onClick={() => { void addExample(); }}><Plus size={15} /> Add to dataset</button>}
        </div>}
      </section>
      {!demo && <section className="panel padding form-stack"><h2>Checkpoint</h2>
        <label>Trained run<select disabled={working || testing || explaining || camera || microphone} value={run.id} onChange={event => { setRunId(event.target.value); setResult(undefined); setExplanation(undefined); setTestResults(undefined); setInput(undefined); setTimeline([]); }}>
          {runs.map(item => <option value={item.id} key={item.id}>{item.name} · Epoch {item.bestEpoch ?? item.checkpoint}</option>)}
        </select></label>
        <button className="button" onClick={next}>Export model <ArrowRight size={15} /></button>
      </section>}
    </aside>
    {save && <Modal title="Save test case" close={() => setSave(false)}><form className="form-stack" onSubmit={event => { event.preventDefault(); void saveTest(); }}>
      <label>Expected output<input required type={regression ? 'number' : 'text'} step={regression ? 'any' : undefined} maxLength={500} value={expected} onChange={event => setExpected(event.target.value)} /></label>
      {run.task === 'image-multilabel' && <small>Separate multiple labels with commas.</small>}<button className="button primary">Save test case</button>
    </form></Modal>}
  </div>;
}
