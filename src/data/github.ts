import { z } from 'zod';
import { createProject, type Project } from '../domain';
import { parseProject } from './schema';

const experimentPath = 'forge/project.json';
const limit = 900 * 1024;
const sha = z.string().regex(/^[a-f0-9]{40}$/);
const referenceSchema = z.object({ object: z.object({ sha }) });
const gitCommitSchema = z.object({ tree: z.object({ sha }) });
const newObjectSchema = z.object({ sha });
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

function experimentSnapshot(project: Project) {
  const { name, task, labels, model, config, augment, graph, columns, target } = project;
  return {
    version: 1, name, task, labels, model, config, augment, graph, columns, target,
    runs: project.runs.filter(run => run.checkpoint).slice(0, 10).map(run => ({
      name: run.name, datasetHash: run.datasetHash, status: run.status, model: run.model, config: run.config,
      checkpoint: run.bestEpoch ?? run.checkpoint, metrics: run.metrics, backend: run.backend,
    })),
  };
}

export async function pushExperiment(raw: string, token: string, branch: string, base: string, project: Project, draft: boolean, signal: AbortSignal): Promise<ExperimentPublication> {
  const repo = githubRepository(raw);
  const head = reference(branch);
  const request = endpoint(repo, token, signal);
  const metadata = base.trim() ? undefined : repositorySchema.parse(await (await request('')).json());
  const baseBranch = reference(base.trim() || metadata!.default_branch);
  if (head === baseBranch) throw new Error('Choose a new experiment branch name.');
  const content = JSON.stringify(experimentSnapshot(project), null, 2) + '\n';
  if (new TextEncoder().encode(content).byteLength > limit) throw new Error('The experiment file exceeds 900 KB.');

  const { object } = referenceSchema.parse(await (await request('/git/ref/heads/' + encodeURIComponent(baseBranch))).json());
  const { tree } = gitCommitSchema.parse(await (await request(`/git/commits/${object.sha}`)).json());
  const nextTree = newObjectSchema.parse(await (await request('/git/trees', {
    base_tree: tree.sha, tree: [{ path: experimentPath, mode: '100644', type: 'blob', content }],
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
      body: 'This experiment records the Forge architecture, training settings, and run metrics in `forge/project.json`.',
    })).json());
    return { branchUrl, compareUrl, pullUrl: `${root}/pull/${pull.number}` };
  } catch (error) {
    return { branchUrl, compareUrl, draftError: error instanceof Error ? error.message : 'GitHub could not open a draft pull request.' };
  }
}

export async function pullExperiment(repo: string, token: string, revision: string, signal: AbortSignal) {
  const request = endpoint(repo, token, signal);
  const ref = revision ? reference(revision) : '';
  const payload = await request(`/contents/${experimentPath}${ref ? '?ref=' + encodeURIComponent(ref) : ''}`);
  const info = z.object({ encoding: z.literal('base64'), content: z.string().max(3 * limit), size: z.number().int().min(1).max(limit) }).parse(await payload.json());
  const raw = new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(atob(info.content.replace(/\s/g, '')), char => char.charCodeAt(0)));
  const stored = z.looseObject({ version: z.literal(1), name: z.string(), task: z.string() }).parse(JSON.parse(raw));
  const { name, task, labels, model, config, augment, graph, columns, target } = stored;
  const base = createProject(name, task as Project['task']);
  return parseProject({ ...base, task, labels, model, config, augment, graph, columns, target });
}
