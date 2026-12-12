import { execFile } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { lstat, mkdir, readFile, realpath, rename, rm, writeFile } from 'node:fs/promises';
import { extname, join, resolve } from 'node:path';
import { promisify } from 'node:util';
import { readBundle } from '../../src/data/bundle';
import { backupLimit, readLimited, verifiedAssets } from './data';

const exec = promisify(execFile);
const archive = 'forge/lfs-project.forja';
const attributes = 'forge/.gitattributes';
const rule = 'lfs-project.forja filter=lfs diff=lfs merge=lfs -text';

const git = async (directory: string, ...args: string[]) =>
  (await exec('git', ['-C', directory, ...args], { encoding: 'utf8', timeout: 60_000 })).stdout.trim();

async function existingFile(path: string) {
  const info = await lstat(path).catch(error => {
    if (error.code === 'ENOENT') return undefined;
    throw error;
  });
  if (info && !info.isFile()) throw new Error('Forge backup paths must be regular files.');
  return Boolean(info);
}

async function replaceFile(path: string, bytes: Uint8Array | string) {
  const temporary = `${path}.forge-${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, bytes, { flag: 'wx' });
    await rename(temporary, path);
  } finally { await rm(temporary, { force: true }); }
}

export async function stageLfsBackup(projectPath: string, repository: string) {
  if (extname(projectPath).toLowerCase() !== '.forja') throw new Error('Choose a Forge project backup ending in .forja.');
  const root = await realpath(await git(resolve(repository), 'rev-parse', '--show-toplevel'));
  try { await git(root, 'lfs', 'version'); }
  catch { throw new Error('Install Git LFS to stage a large Forge backup.'); }
  if (await git(root, 'status', '--porcelain', '--untracked-files=all', '--', archive, attributes)) {
    throw new Error('Commit or move existing changes to the Forge backup files before staging another backup.');
  }

  const bytes = await readLimited(projectPath, backupLimit + 4 * 1024 ** 2);
  await verifiedAssets(projectPath, readBundle(bytes));
  const checksum = createHash('sha256').update(bytes).digest('hex');
  const folder = join(root, 'forge');
  await mkdir(folder, { recursive: true });
  if (await realpath(folder) !== folder) throw new Error('The repository’s forge folder must be a regular directory.');

  const targetFile = join(root, archive);
  const attributeFile = join(root, attributes);
  const targetExists = await existingFile(targetFile);
  const attributesExist = await existingFile(attributeFile);
  if (targetExists && !await git(root, 'ls-files', '--', archive)) {
    throw new Error('Move the existing untracked Forge backup before staging a replacement.');
  }
  if (attributesExist && !await git(root, 'ls-files', '--', attributes)) {
    throw new Error('Commit or move the existing untracked Forge attributes before staging a backup.');
  }
  const previousRules = attributesExist ? await readFile(attributeFile, 'utf8') : '';
  await git(root, 'lfs', 'install', '--local');
  const lines = previousRules.trimEnd();
  const nextRules = lines ? `${lines}\n${rule}\n` : `${rule}\n`;
  if (!previousRules.split(/\r?\n/).includes(rule)) await replaceFile(attributeFile, nextRules);
  const filter = await git(root, 'check-attr', 'filter', '--', archive);
  if (!filter.endsWith(': filter: lfs')) throw new Error('Another Git attribute overrides the LFS filter for the Forge backup.');
  await replaceFile(targetFile, bytes);
  await git(root, 'add', '--force', '--', archive, attributes);
  const length = Number(await git(root, 'cat-file', '-s', `:${archive}`));
  if (!Number.isFinite(length) || length > 512) throw new Error('Git did not stage the Forge backup as an LFS pointer.');
  const pointer = await git(root, 'show', `:${archive}`);
  const expected = `version https://git-lfs.github.com/spec/v1\noid sha256:${checksum}\nsize ${bytes.byteLength}`;
  if (pointer !== expected) throw new Error('The Git LFS pointer does not match the validated Forge backup.');
  return archive;
}
