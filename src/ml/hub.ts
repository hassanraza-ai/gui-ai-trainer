import { downloadFile, uploadFiles } from '@huggingface/hub';
import { exportCheckpoint, importBundle } from '../data/bundle';
import { publishingLicense } from '../data/publishing-license';
import type { Checkpoint } from '../data/db';
import type { Project, Run } from '../domain';
import { completeOnnx, modelCard } from './exports';

const checkpointPath = 'forge/checkpoint.forja';
const checkpointLimit = 50 * 1024 ** 2;

export function modelRepository(raw: string) {
  const name = raw.trim();
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/.test(name) || name.includes('..') || name.includes('--')) {
    throw new Error('Enter a Hugging Face model repository as owner/model.');
  }
  return { type: 'model' as const, name };
}

export async function publishModel(repoName: string, accessToken: string, project: Project, run: Run, checkpoint: Checkpoint,
  licenses: { model: string; dataset: string }, signal: AbortSignal) {
  const repo = modelRepository(repoName);
  const modelLicense = publishingLicense(licenses.model);
  const datasetLicense = publishingLicense(licenses.dataset);
  const packaged = exportCheckpoint(project, run, checkpoint);
  const onnx = await completeOnnx(run, checkpoint);
  const content = (bytes: Uint8Array) => new Blob([Uint8Array.from(bytes).buffer], { type: 'application/octet-stream' });
  const card = modelCard({ ...project, description: '' }, run) +
    `\n- Model license reported by the publisher: ${modelLicense.name}\n- Training data license reported by the publisher: ${datasetLicense.name}\n`;
  const result = await uploadFiles({
    repo, accessToken, abortSignal: signal, useXet: false, useWebWorkers: false,
    commitTitle: 'Publish Forge checkpoint',
    files: [
      { path: checkpointPath, content: content(packaged) },
      { path: 'forge/model.onnx', content: content(onnx) },
      { path: 'forge/model-card.md', content: new Blob([card], { type: 'text/markdown' }) },
    ],
  });
  if (!result) throw new Error('Hugging Face did not return a commit for this upload.');
  return `https://huggingface.co/${repo.name}/tree/main/forge`;
}

export async function restoreModel(repoName: string, accessToken: string, signal: AbortSignal) {
  const repo = modelRepository(repoName);
  const archive = await downloadFile({ repo, path: checkpointPath, accessToken: accessToken || undefined, fetch: (input, init) => fetch(input, { ...init, signal }) });
  if (!archive) throw new Error('This repository has no Forge checkpoint package.');
  if (archive.size > checkpointLimit) throw new Error('The Forge checkpoint exceeds the 50 MB import limit.');
  return importBundle(archive, undefined, true);
}
