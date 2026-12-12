import { execFile } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { promisify } from 'node:util';
import proto from 'onnx-proto';
import { githubRepository } from '../../src/data/github';
import { readLimited } from './data';

const exec = promisify(execFile);
const uploadLimit = 192 * 1024 ** 2;

export async function publishReleaseModel(file: string, repository: string, tag: string) {
  const repo = githubRepository(repository);
  if (!/^[a-z0-9][a-z0-9_.\/-]{0,120}$/i.test(tag) || tag.includes('..') || tag.split('/').some(part => !part || part.startsWith('.'))) {
    throw new Error('Enter the tag of an existing GitHub Release.');
  }
  const name = basename(file);
  if (!/^[a-z0-9][a-z0-9._-]{0,120}\.onnx$/i.test(name)) {
    throw new Error('Choose an ONNX file named with letters, numbers, periods, underscores or hyphens.');
  }

  const bytes = await readLimited(file, uploadLimit);
  try {
    const { graph, irVersion } = proto.onnx.ModelProto.decode(bytes);
    if (!irVersion || !graph?.input?.length || !graph.output?.length ||
      graph.initializer?.some(tensor => tensor.externalData?.length || tensor.dataLocation === proto.onnx.TensorProto.DataLocation.EXTERNAL)) {
      throw new Error('An embedded ONNX model is required.');
    }
  } catch {
    throw new Error('Choose a valid standalone ONNX model with embedded weights.');
  }

  const directory = await mkdtemp(join(tmpdir(), 'forge-release-'));
  try {
    const snapshot = join(directory, name);
    await writeFile(snapshot, bytes, { flag: 'wx', mode: 0o600 });
    try {
      await exec('gh', ['release', 'upload', '--repo', `github.com/${repo}`, '--', tag, snapshot], {
        timeout: 120_000,
        env: { ...process.env, GH_PROMPT_DISABLED: '1', GH_DEBUG: '' },
      });
    } catch (cause) {
      const error = cause as { code?: unknown; stderr?: string; killed?: boolean };
      if (error.code === 'ENOENT') throw new Error('Install and authenticate the GitHub CLI before publishing.');
      if (error.killed) throw new Error('The GitHub upload timed out. Check the release assets before retrying.');
      const message = error.stderr?.trim().replace(/\b(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]+/g, '[token]');
      throw new Error(message || 'GitHub did not accept the release asset. Check the tag and Contents write permission.');
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
  return `https://github.com/${repo}/releases/tag/${encodeURIComponent(tag)}`;
}
