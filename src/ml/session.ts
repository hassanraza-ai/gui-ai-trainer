import { useEffect, useRef, useState } from 'react';
import type { Log } from '../App';
import { db } from '../data/db';
import { datasetHash, datasetHealth } from '../data/dataset';
import { defaultAugment, errorMessage, isDetection, isSegmentation, isPose, uid, type Project, type Run, type SearchTrial } from '../domain';
import { graphError, mobileTrainingError, usesAugmentation } from './spec';
import type { WorkerRequest, WorkerResponse } from './protocol';
import { searchCandidates } from './search';

export const mobileSearchError = 'Run AutoML on a desktop. On phones and tablets you can train one small tabular model at a time.';

type Apply = (id: string, apply: (project: Project) => Project, record?: boolean) => void;
type SearchProgress = { id: string; projectId: string; started: number; total: number; current: number; stopping?: 'canceled' | 'budget' };
type TrialInput = { trial: SearchTrial; name: string; signal: AbortSignal };
type StartOptions = { resume?: Run; fork?: Run; candidate?: TrialInput };

export function newModelWorker() {
  const worker = new Worker(new URL('./train.worker.ts', import.meta.url), { type: 'module', name: 'forge-model' });
  askWorker(worker, { type: 'configure', baseUrl: new URL(import.meta.env.BASE_URL, document.baseURI).href });
  return worker;
}
export function askWorker(worker: Worker, request: WorkerRequest) {
  worker.postMessage(request);
}

export async function getRunCheckpoint(run: Run) {
  const best = run.bestEpoch || run.checkpoint;
  if (!best) throw new Error('Train at least one epoch to create a checkpoint.');
  const checkpoint = await db.checkpoints.get([run.id, best]);
  if (!checkpoint) throw new Error('The local checkpoint is missing. Restore a Forge backup or train a new model.');
  return checkpoint;
}

export function useTrainingSession(write: Apply, log: Log) {
  const mobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const worker = useRef<Worker | null>(null);
  const lock = useRef(false);
  const searchController = useRef<AbortController | null>(null);
  const [context, setContext] = useState<{ projectId: string; runId: string; status: 'starting' | 'running' | 'paused' | 'stopping' }>();
  const [message, setMessage] = useState('');
  const [fraction, setFraction] = useState(0);
  const [tensors, setTensors] = useState<{ runId: string; value: import('./device').TensorStats }>();
  const [backend, setBackend] = useState('');
  const [search, setSearch] = useState<SearchProgress>();

  useEffect(() => () => { searchController.current?.abort(); worker.current?.terminate(); }, []);

  async function start(project: Project, { resume: requested, fork: source, candidate }: StartOptions = {}) {
    if (lock.current || (searchController.current && !candidate)) return;
    if (mobile) {
      const model = requested ?? source;
      const input = model ? { ...project, config: requested?.config ?? project.config, model: model.model } : project;
      const problem = mobileTrainingError(input, model?.preprocess);
      if (problem) { log(problem, 'error'); return; }
    }
    lock.current = true;
    let run: Run | undefined;
    let activeWorker: Worker | undefined;
    let done: () => void;
    const completion = new Promise<void>(resolve => { done = resolve; });
    function patch(change: (run: Run) => Run) {
      write(project.id, value => ({ ...value, runs: value.runs.map(item => item.id === run?.id ? change(item) : item) }), false);
    }
    function dispose() {
      activeWorker?.terminate();
      worker.current = null;
      lock.current = false;
      setContext(undefined);
      done();
    }
    try {
      const currentHash = await datasetHash(project);
      if (candidate?.signal.aborted) { dispose(); return; }
      let input = project;
      let checkpoint;
      let initialWeights;
      if (requested) {
        if (requested.datasetHash !== currentHash) throw new Error('The dataset changed after this run. Start a new run to train with your changes.');
        checkpoint = (await db.checkpoints.where('runId').equals(requested.id).sortBy('epoch')).at(-1);
        if (checkpoint && checkpoint.epoch >= requested.config.epochs) throw new Error('This run has already reached its final epoch.');
        run = {
          ...requested, status: 'running', error: undefined,
          metrics: checkpoint?.progress?.metrics ?? requested.metrics,
          bestEpoch: checkpoint?.progress?.bestEpoch ?? requested.bestEpoch,
          checkpoint: checkpoint?.epoch ?? requested.checkpoint,
          preprocess: checkpoint?.progress?.preprocess ?? requested.preprocess,
        };
        input = { ...project, model: run.model, config: run.config };
        if (!checkpoint && run.forkedFrom) {
          initialWeights = await db.checkpoints.get([run.forkedFrom.runId, run.forkedFrom.epoch]);
          if (!initialWeights) throw new Error('The checkpoint this run started from is missing. Restore its project backup or start a new run.');
        }
      } else {
        const error = graphError(project.graph);
        if (error) throw new Error(error);
        if (datasetHealth(project).split.train < 2) throw new Error('Add at least two labeled training examples in Data.');
        if (project.runs.length >= 200) throw new Error('This project already contains 200 saved runs.');
        if (source) {
          if (source.datasetHash !== currentHash || source.task !== project.task || !source.preprocess) {
            throw new Error('The dataset differs from the selected run. Restore its dataset before forking.');
          }
          initialWeights = await getRunCheckpoint(source);
          input = { ...project, model: source.model };
        }
        run = {
          id: uid(), name: candidate?.name ?? `Run ${String(project.runs.length + 1).padStart(2, '0')}`, notes: '', status: 'running',
          createdAt: new Date().toISOString(), config: project.config, model: input.model, task: project.task, labels: source?.labels ?? project.labels,
          augment: usesAugmentation(project.graph) ? project.augment : defaultAugment, datasetHash: currentHash, metrics: [], trial: candidate?.trial,
          preprocess: source?.preprocess,
          forkedFrom: source && initialWeights ? { runId: source.id, name: source.name, epoch: initialWeights.epoch } : undefined,
        };
      }
      const initial = run;
      write(project.id, value => ({ ...value, runs: [initial, ...value.runs.filter(item => item.id !== initial.id)] }), false);
      setContext({ projectId: project.id, runId: run.id, status: 'starting' });
      setTensors(undefined);
      setBackend('');
      setMessage('Starting training worker…');
      setFraction((checkpoint?.epoch ?? 0) / run.config.epochs);
      activeWorker = newModelWorker();
      worker.current = activeWorker;
      activeWorker.onmessage = (event: MessageEvent<WorkerResponse>) => {
        const data = event.data;
        if (data.type === 'state') {
          setContext(value => value && value.status !== 'stopping' ? { ...value, status: data.status } : value);
          setMessage(data.message);
          if (data.backend) setBackend(data.backend);
          if (data.backend || data.preprocess) patch(item => ({ ...item, backend: data.backend ?? item.backend, preprocess: data.preprocess ?? item.preprocess }));
          log(data.message);
        } else if (data.type === 'progress') {
          setMessage(data.message);
          if (data.fraction !== undefined) setFraction(data.fraction);
        } else if (data.type === 'restore') {
          patch(item => ({ ...item, checkpoint: data.epoch, metrics: data.metrics, bestEpoch: data.bestEpoch, preprocess: data.preprocess }));
        } else if (data.type === 'epoch') {
          if (run && data.tensors) setTensors({ runId: run.id, value: data.tensors });
          patch(item => ({ ...item, checkpoint: data.metric.epoch, bestEpoch: data.bestEpoch, metrics: [...item.metrics.filter(metric => metric.epoch < data.metric.epoch), data.metric], predictions: data.predictions }));
          log(`Epoch ${data.metric.epoch} · loss ${data.metric.loss.toFixed(4)} · ${data.metric.samplesPerSecond.toFixed(0)} examples/s`);
        } else if (data.type === 'finish') {
          patch(item => ({ ...item, status: data.status, predictions: data.predictions.length ? data.predictions : item.predictions, evaluatedOn: data.evaluatedOn }));
          setMessage(data.message);
          if (data.status === 'completed') setFraction(1);
          log(data.message, 'success');
          dispose();
        } else if (data.type === 'error') {
          fail(data.message);
        }
      };
      function fail(message: string) {
        patch(item => ({ ...item, status: 'failed', error: message }));
        log(message, 'error');
        dispose();
      }
      activeWorker.onerror = event => fail(event.message || 'The training worker stopped unexpectedly.');
      askWorker(activeWorker, { type: 'train', project: { ...input, runs: [], tests: [], datasetSnapshots: undefined }, run, resume: checkpoint, initialWeights, mobile });
      await completion;
    } catch (error) {
      const message = errorMessage(error);
      if (run) patch(item => ({ ...item, status: 'failed', error: message }));
      log(message, 'error');
      dispose();
    }
  }

  function control(type: 'pause' | 'resume' | 'stop') {
    if (!worker.current) return;
    if (type === 'stop') setContext(value => value ? { ...value, status: 'stopping' } : value);
    askWorker(worker.current, { type });
  }

  function stopSearch(reason: 'canceled' | 'budget' = 'canceled') {
    if (!searchController.current || searchController.current.signal.aborted) return;
    searchController.current.abort(reason);
    setSearch(value => value && { ...value, stopping: reason });
    control('stop');
  }

  async function startSearch(project: Project, total: number, minutes: number) {
    if (lock.current || searchController.current || isDetection(project.task) || isSegmentation(project.task) || isPose(project.task)) return;
    if (mobile) { log(mobileSearchError, 'error'); return; }
    const health = datasetHealth(project);
    const problem = graphError(project.graph) ?? (health.split.train < 2 ? 'Add at least two labeled training examples.' :
      !health.split.val ? 'Add labeled validation examples to rank trials.' : health.exactLeaks ? 'Resolve the reported split leak first.' : undefined);
    if (problem) { log(problem, 'error'); return; }
    if (project.runs.length + total > 200) { log('This search would exceed the project limit of 200 saved runs.', 'error'); return; }

    const id = uid();
    const controller = new AbortController();
    searchController.current = controller;
    const started = Date.now();
    const deadline = started + minutes * 60_000;
    const number = new Set(project.runs.flatMap(run => run.trial ? [run.trial.id] : [])).size + 1;
    const timer = window.setTimeout(() => stopSearch('budget'), minutes * 60_000);
    try {
      for (const candidate of searchCandidates(project, id, total)) {
        if (Date.now() >= deadline) stopSearch('budget');
        if (controller.signal.aborted) break;
        const current = candidate.trial.index;
        setSearch({ id, projectId: project.id, started, total, current });
        await start(candidate.project, { candidate: { trial: candidate.trial, name: `Search ${number} · Trial ${current}`, signal: controller.signal } });
      }
      const reason = controller.signal.reason;
      log(reason === 'budget' ? 'AutoML reached its time budget.' : reason === 'canceled' ? 'AutoML canceled. Scored trials were kept.' : 'AutoML search finished.', 'success');
    } catch (error) { log(errorMessage(error), 'error'); }
    finally {
      window.clearTimeout(timer);
      searchController.current = null;
      setSearch(undefined);
    }
  }

  useEffect(() => {
    const hidden = () => {
      if (!context || !document.hidden || context.status !== 'running') return;
      void db.projects.get(context.projectId).then(project => {
        if (project?.runs.find(run => run.id === context.runId)?.config.pauseHidden && document.hidden) control('pause');
      });
    };
    document.addEventListener('visibilitychange', hidden);
    return () => document.removeEventListener('visibilitychange', hidden);
  }, [context]);

  return { context, message, fraction, backend, tensors, mobile, start, control, search, startSearch, stopSearch };
}

export type TrainingSession = ReturnType<typeof useTrainingSession>;
