import * as hub from '@huggingface/hub';
import type { SpaceHardwareFlavor } from '@huggingface/hub';
import worker from './managed.py?raw';
import { db } from '../data/db';
import type { Project } from '../domain';
import { createJob } from './jobs';

export type ManagedJob = { repository: string; namespace: string; jobId?: string };
export type ManagedHardware = Awaited<ReturnType<typeof hub.listJobHardware>>[number];
const path = 'forge-run.forge-result';
const jobName = 'project.forge-job';
const workerName = 'forge_managed.py';
const logLabel = 'forge-job';
const tokenFormat = /^hf_[a-zA-Z0-9]{8,}$/;

function credentials(token: string) {
  const accessToken = token.trim();
  if (!tokenFormat.test(accessToken)) throw new Error('Enter a Hugging Face access token with dataset write and Jobs permissions.');
  return { accessToken: accessToken as `hf_${string}` };
}

function fetchWith(signal?: AbortSignal): typeof fetch {
  return (input, init) => fetch(input, { ...init, signal: signal && init?.signal ? AbortSignal.any([signal, init.signal]) : signal ?? init?.signal });
}

export async function managedHardware() {
  const hardware = await hub.listJobHardware();
  return hardware.filter(item => item.name === 'cpu-basic' || item.accelerator?.manufacturer === 'Nvidia')
    .filter(item => Number.isFinite(item.unitCostUSD) && item.unitCostUSD >= 0);
}

export async function submitManagedJob(options: {
  project: Project; token: string; hardware: ManagedHardware; minutes: number; progress: (message: string) => void; signal?: AbortSignal;
}) {
  const { project, token, hardware, minutes, progress, signal } = options;
  const auth = credentials(token);
  if (!Number.isInteger(minutes) || minutes < 5 || minutes > 120) throw new Error('Choose a 5 to 120 minute runtime limit.');
  const apiFetch = fetchWith(signal);
  const identity = await hub.whoAmI({ ...auth, fetch: apiFetch });
  if (identity.type !== 'user' || !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}$/.test(identity.name)) throw new Error('Use a personal account token to start a job.');
  const { name: namespace } = identity;
  const id = crypto.randomUUID();
  const managed: ManagedJob = { repository: `${namespace}/forge-job-${id}`, namespace };
  const repo = { type: 'dataset' as const, name: managed.repository as `${string}/${string}` };
  const packageBytes = await createJob(project, progress);
  signal?.throwIfAborted();
  progress('Creating a private Hugging Face dataset…');
  await hub.createRepo({ ...auth, repo, visibility: 'private', fetch: apiFetch });
  await db.preferences.put({ key: 'managed:' + project.id, value: JSON.stringify(managed) });
  const remote = await hub.datasetInfo({ ...auth, name: repo.name, fetch: apiFetch });
  if (!remote.private) throw new Error('Forge could not confirm that the job dataset is private.');
  progress('Uploading training and validation examples…');
  const commit = await hub.uploadFiles({
    ...auth, repo, commitTitle: 'Package Forge training job', useXet: false, useWebWorkers: false, abortSignal: signal,
    fetch: apiFetch, files: [{ path: jobName, content: new Blob([packageBytes]) }, { path: workerName, content: new Blob([worker]) }],
  });
  if (!commit) throw new Error('Hugging Face did not return the uploaded job revision.');
  progress('Starting the managed training job…');
  const compute = await hub.runJob({
    ...auth, fetch: apiFetch, namespace, flavor: hardware.name as SpaceHardwareFlavor,
    dockerImage: hardware.accelerator ? 'pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime' : 'python:3.12-slim',
    timeoutSeconds: minutes * 60, attempts: 1, labels: { [logLabel]: id },
    volumes: [{ source: repo, mountPath: '/forge-input', revision: commit.commit.oid, readOnly: true }],
    secrets: { HF_TOKEN: auth.accessToken },
    environment: { FORGE_DATASET: repo.name, HF_HUB_DISABLE_TELEMETRY: '1', OPENBLAS_NUM_THREADS: '1', OMP_NUM_THREADS: '1' },
    command: ['sh', '-ec', [
      hardware.accelerator ? 'true' : 'python -m pip install --index-url https://download.pytorch.org/whl/cpu torch',
      'python -m pip install numpy pillow onnxruntime tokenizers huggingface_hub',
      'python /forge-input/forge_managed.py /forge-input/project.forge-job "$FORGE_DATASET"',
    ].join(' && ')],
  });
  managed.jobId = compute.id;
  await db.preferences.put({ key: 'managed:' + project.id, value: JSON.stringify(managed) });
  return managed;
}

export async function pastManagedJob(projectId: string) {
  const item = await db.preferences.get('managed:' + projectId);
  return item ? JSON.parse(item.value) as ManagedJob : undefined;
}

export async function managedStatus(job: ManagedJob, token: string, signal?: AbortSignal) {
  if (!job.jobId) return { stage: 'Upload created' };
  const { status } = await hub.getJob({ ...credentials(token), namespace: job.namespace, jobId: job.jobId, fetch: fetchWith(signal) });
  return status;
}

export async function stopManagedJob(job: ManagedJob, token: string, signal?: AbortSignal) {
  if (!job.jobId) return;
  await hub.cancelJob({ ...credentials(token), namespace: job.namespace, jobId: job.jobId, fetch: fetchWith(signal) });
}

export async function managedResult(job: ManagedJob, token: string, signal?: AbortSignal) {
  const repo = { type: 'dataset' as const, name: job.repository as `${string}/${string}` };
  const result = await hub.downloadFile({ ...credentials(token), repo, path, fetch: fetchWith(signal), xet: false });
  if (!result) throw new Error('The job has not uploaded a result yet.');
  return result;
}

export function managedLogs(job: ManagedJob, token: string, signal?: AbortSignal) {
  if (!job.jobId) throw new Error('This job has no managed logs yet.');
  return hub.streamJobLogs({ ...credentials(token), namespace: job.namespace, jobId: job.jobId, fetch: fetchWith(signal) });
}
