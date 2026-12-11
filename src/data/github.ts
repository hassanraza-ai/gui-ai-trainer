import { z } from 'zod';
import { createProject, type Project } from '../domain';
import { parseProject } from './schema';
import { exportBundle, importBundle } from './bundle';
import { digest } from './db';

const experimentPath = 'forge/project.json';
const limit = 900 * 1024;
export const githubBackupLimit = 32 * 1024 ** 2;
const archivePath = 'forge/project.forja';
const sha = z.string().regex(/^[a-f0-9]{40}$/);
const referenceSchema = z.object({ object: z.object({ sha }) });
const gitCommitSchema = z.object({ tree: z.object({ sha }) });
const newObjectSchema = z.object({ sha });
const archiveSchema = z.object({ sha, size: z.int().positive().max(githubBackupLimit), sha256: z.string().regex(/^[a-f0-9]{64}$/) });
type Archive = z.infer<typeof archiveSchema>;
const pullSchema = z.object({ number: z.number().int().positive() });
export type ExperimentPublication = { branchUrl: string; compareUrl: string; pullUrl?: string; draftError?: string };
const repositorySchema = z.object({ default_branch: z.string() });

export function githubRepository(raw: string) {
  const repo = raw.trim();
  if (!/^[a-z0-9][a-z0-9-]{0,38}\/[a-z0-9_.-]{1,100}$/i.test(repo) || repo.endsWith('/.') || repo.endsWith('/..')) {
    throw new Error('Enter a GitHub repository as owner/repository.');
  }
  return repo;
}

function reference(raw: string) {
  const name = raw.trim();
  if (!/^[a-z0-9][a-z0-9_./-]{0,120}$/i.test(name) || name.includes('..') ||
      name.split('/').some(part => !part || part.startsWith('.') || part.endsWith('.') || part.endsWith('.lock'))) {
    throw new Error('Enter a valid branch name.');
  }
  return name;
}

function endpoint(raw: string, token: string, signal: AbortSignal) {
  const repo = githubRepository(raw);
  return async (suffix: string, body?: object) => {
    const response = await fetch(`https://api.github.com/repos/${repo}${suffix}`, {
      method: body ? 'POST' : 'GET', signal,
      headers: {
        Accept: 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2026-03-10',
        ...(body ? { 'Content-Type': 'application/json' } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: body && JSON.stringify(body),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({})) as { message?: string };
      throw new Error(`GitHub returned ${response.status}. ${problem.message ?? 'Check the repository and token permissions.'}`);
    }
    return response;
  };
}

function experimentSnapshot(project: Project, archive?: Archive) {
  const { name, task, labels, model, config, augment, graph, columns, target } = project;
  return {
    version: 1, name, task, labels, model, config, augment, graph, columns, target, archive,
    runs: project.runs.filter(run => run.checkpoint).slice(0, 10).map(run => ({
      name: run.name, datasetHash: run.datasetHash, status: run.status, model: run.model, config: run.config,
      checkpoint: run.bestEpoch ?? run.checkpoint, metrics: run.metrics, backend: run.backend,
    })),
  };
}

function toBase64(bytes: Uint8Array) {
  const parts: string[] = [];
  const block = 24_576;
  for (let offset = 0; offset < bytes.length; offset += block) {
    parts.push(btoa(String.fromCharCode(...bytes.subarray(offset, offset + block))));
  }
  return parts.join('');
}

export async function pushExperiment(raw: string, token: string, branch: string, base: string, project: Project, draft: boolean, signal: AbortSignal, backup = false): Promise<ExperimentPublication> {
  const repo = githubRepository(raw);
  const head = reference(branch);
  const request = endpoint(repo, token, signal);
  const metadata = base.trim() ? undefined : repositorySchema.parse(await (await request('')).json());
  const baseBranch = reference(base.trim() || metadata!.default_branch);
  if (head === baseBranch) throw new Error('Choose a new experiment branch name.');
  const snapshot = experimentSnapshot(project);
  if (new TextEncoder().encode(JSON.stringify(snapshot, null, 2)).byteLength > limit - (backup ? 512 : 1)) throw new Error('The experiment file exceeds 900 KB.');

  const { object } = referenceSchema.parse(await (await request('/git/ref/heads/' + encodeURIComponent(baseBranch))).json());
  const { tree } = gitCommitSchema.parse(await (await request(`/git/commits/${object.sha}`)).json());
  let archive: Archive | undefined;
  if (backup) {
    const bytes = await exportBundle(project, () => signal.throwIfAborted(), githubBackupLimit);
    if (bytes.byteLength > githubBackupLimit) throw new Error('The finished backup exceeds the 32 MB GitHub upload limit.');
    signal.throwIfAborted();
    const sha256 = await digest(bytes.buffer);
    const blob = newObjectSchema.parse(await (await request('/git/blobs', { content: toBase64(bytes), encoding: 'base64' })).json());
    archive = { sha: blob.sha, size: bytes.byteLength, sha256 };
  }
  const content = JSON.stringify({ ...snapshot, archive }, null, 2) + '\n';
  const files = [{ path: experimentPath, mode: '100644', type: 'blob', content }];
  const nextTree = newObjectSchema.parse(await (await request('/git/trees', {
    base_tree: tree.sha, tree: archive ? [...files, { path: archivePath, mode: '100644', type: 'blob', sha: archive.sha }] : files,
  })).json());
  const commit = newObjectSchema.parse(await (await request('/git/commits', {
    message: `Record Forge experiment: ${project.name}`, tree: nextTree.sha, parents: [object.sha],
  })).json());
  await request('/git/refs', { ref: `refs/heads/${head}`, sha: commit.sha });
  const root = `https://github.com/${repo}`;
  const branchUrl = `${root}/tree/${encodeURIComponent(head)}`;
  const compareUrl = `${root}/compare/${encodeURIComponent(baseBranch)}...${encodeURIComponent(head)}?expand=1`;
  if (!draft) return { branchUrl, compareUrl };
  try {
    const pull = pullSchema.parse(await (await request('/pulls', {
      title: `Forge experiment: ${project.name}`, base: baseBranch, head, draft: true,
      body: 'This experiment records the Forge architecture, training settings, and run metrics in `forge/project.json`.' +
        (archive ? '\n\nThe attached `forge/project.forja` contains example data and saved checkpoints.' : ''),
    })).json());
    return { branchUrl, compareUrl, pullUrl: `${root}/pull/${pull.number}` };
  } catch (error) {
    return { branchUrl, compareUrl, draftError: error instanceof Error ? error.message : 'GitHub could not open a draft pull request.' };
  }
}

export async function pullExperiment(repo: string, token: string, revision: string, signal: AbortSignal, backup = false) {
  const request = endpoint(repo, token, signal);
  const ref = revision ? reference(revision) : '';
  const payload = await request(`/contents/${experimentPath}${ref ? '?ref=' + encodeURIComponent(ref) : ''}`);
  const info = z.object({ encoding: z.literal('base64'), content: z.string().max(3 * limit), size: z.number().int().min(1).max(limit) }).parse(await payload.json());
  const raw = new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(atob(info.content.replace(/\s/g, '')), char => char.charCodeAt(0)));
  const stored = z.looseObject({ version: z.literal(1), name: z.string(), task: z.string(), archive: archiveSchema.optional() }).parse(JSON.parse(raw));
  if (backup) {
    if (!stored.archive) throw new Error('This branch has no Forge project backup. Import experiment settings to open it.');
    const expected = stored.archive;
    const response = await request(`/git/blobs/${expected.sha}`);
    const data = z.object({ encoding: z.literal('base64'), size: z.int().positive(), content: z.string().max(2 * githubBackupLimit), sha }).parse(await response.json());
    if (data.sha !== expected.sha || data.size !== expected.size) throw new Error('The backup does not match this experiment.');
    const bytes = Uint8Array.from(atob(data.content.replace(/\s/g, '')), char => char.charCodeAt(0));
    if (bytes.byteLength !== expected.size || await digest(bytes.buffer) !== expected.sha256) throw new Error('The project backup failed its integrity check.');
    signal.throwIfAborted();
    return importBundle(new Blob([bytes]), () => signal.throwIfAborted(), false, githubBackupLimit);
  }
  const { name, task, labels, model, config, augment, graph, columns, target } = stored;
  const base = createProject(name, task as Project['task']);
  return parseProject({ ...base, task, labels, model, config, augment, graph, columns, target });
}
