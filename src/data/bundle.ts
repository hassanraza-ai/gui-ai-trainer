import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate';
import { APP_VERSION, createProject, formatBytes, uid, type Project, type Run } from '../domain';
import { db, digest, getAsset, putAsset, type Checkpoint } from './db';
import { readClip } from '../audio/clips';
import { encodedImage } from './dataset';
import { parseCheckpoint, parseProject, parseRecipe } from './schema';
import { cleanText } from '../text/format';

const maximum = 220 * 1024 ** 2;
const datasetHistoryPath = 'dataset-versions.json';
const json = (value: unknown) => strToU8(JSON.stringify(value, null, 2));

export function projectAssets(project: Project) {
  return new Map([
    ...project.samples.map(sample => [sample.hash, sample.mime] as const),
    ...project.tests.flatMap(test => test.hash ? [[test.hash, test.mime ?? 'image/png'] as const] : []),
  ]);
}

export async function exportBundle(project: Project, progress?: (message: string) => void, limit = maximum, storage: {
  getAsset: (hash: string) => Promise<Blob>;
  checkpoints: (runId: string) => Promise<Checkpoint[]>;
} = {
  getAsset,
  checkpoints: (runId: string) => db.checkpoints.where('runId').equals(runId).toArray(),
}) {
  const entries: Record<string, Uint8Array> = Object.create(null);
  const { tests, datasetSnapshots, saveRevision: _saveRevision, ...metadata } = project;
  entries['project.json'] = json({ ...metadata, tests: tests.map(({ row: _row, ...test }) => test) });
  if (datasetSnapshots?.length) entries[datasetHistoryPath] = strToU8(JSON.stringify(datasetSnapshots));
  entries['assets/test-rows.json'] = json(Object.fromEntries(tests.flatMap(test => test.row ? [[test.id, test.row]] : [])));
  const code = project.graph.tableTransform || project.graph.tableExtension || project.runs.some(run =>
    run.preprocess?.kind === 'table' && (run.preprocess.customTransform || run.preprocess.transformExtension));
  entries['README.md'] = strToU8('# Forge project backup\n\nOpen this file with Import project in Forge. This backup includes example data and available checkpoints.\n' +
    (code ? '\nThis project requires custom JavaScript preprocessing. Review it under Advanced custom table transform. Forge runs it in a bounded sandbox. Install the exact version of any referenced extension.\n' : ''));
  let bytes = Object.values(entries).reduce((size, entry) => size + entry.byteLength, 0);
  const checkBudget = () => {
    if (bytes > limit) throw new Error(`The project exceeds the ${formatBytes(limit)} backup limit. Export the recipe or back up a smaller project.`);
  };
  checkBudget();
  let index = 0;
  const assets = projectAssets(project);
  for (const hash of assets.keys()) {
    progress?.(`Packing example ${++index} of ${assets.size}`);
    const blob = await storage.getAsset(hash);
    bytes += blob.size;
    checkBudget();
    entries[`assets/${hash}`] = new Uint8Array(await blob.arrayBuffer());
  }
  for (const run of project.runs) {
    for (const { weights, ...meta } of await storage.checkpoints(run.id)) {
      const metadata = json(meta);
      bytes += weights.byteLength + metadata.byteLength;
      checkBudget();
      const path = `runs/${run.id}/${meta.epoch}`;
      entries[`${path}/checkpoint.json`] = metadata;
      entries[`${path}/weights.bin`] = new Uint8Array(weights);
    }
    const metrics = json(run.metrics);
    bytes += metrics.byteLength;
    checkBudget();
    entries[`runs/${run.id}/metrics.json`] = metrics;
  }
  return new Uint8Array(zipSync(entries, { level: 0 }));
}

export function exportCheckpoint(project: Project, run: Run, checkpoint: Checkpoint) {
  if (checkpoint.runId !== run.id || !run.preprocess) throw new Error('The selected run has no portable checkpoint.');
  const { weights, ...meta } = checkpoint;
  if (weights.byteLength > 48 * 1024 ** 2) throw new Error('Publishing supports checkpoints up to 48 MB.');
  const snapshot = createProject(project.name, run.task);
  const publishedRun: Run = {
    id: run.id, name: run.name, notes: '', status: 'completed', createdAt: run.createdAt,
    config: run.config, model: run.model, task: run.task, labels: run.labels, augment: run.augment,
    datasetHash: run.datasetHash, preprocess: run.preprocess, metrics: [], checkpoint: checkpoint.epoch, bestEpoch: checkpoint.epoch, backend: run.backend,
  };
  const { progress: _progress, ...portable } = meta;
  const path = `runs/${run.id}/${meta.epoch}`;
  return new Uint8Array(zipSync({
    'project.json': json({
      ...snapshot, model: run.model, config: run.config, labels: run.labels, augment: run.augment, runs: [publishedRun],
    }),
    [`${path}/checkpoint.json`]: json(portable),
    [`${path}/weights.bin`]: new Uint8Array(weights),
  }, { level: 0 }));
}

export function readBundle(bytes: Uint8Array, modelOnly = false, limit = maximum + 4 * 1024 ** 2) {
  if (bytes.byteLength > limit) throw new Error('The project backup exceeds the import budget.');
  let total = 0;
  let count = 0;
  const entries = unzipSync(bytes, { filter: item => {
    const safe = item.name === datasetHistoryPath || /^(project\.json|assets\/([a-f0-9]{64}|test-rows\.json)|runs\/[\w-]{1,128}\/\d{1,3}\/(checkpoint\.json|weights\.bin))$/.test(item.name);
    if (!safe) return false;
    if (item.name === datasetHistoryPath && item.originalSize > 44 * 1024 ** 2) throw new Error('The dataset version history is too large.');
    total += item.originalSize;
    if (++count > 14_000 || total > limit) throw new Error('The archive expands beyond the allowed size.');
    return true;
  } });
  if (!entries['project.json']) throw new Error('This archive does not contain a Forge project.');
  if (entries['project.json'].length > 20 * 1024 ** 2) throw new Error('The project manifest is too large.');
  const manifest = JSON.parse(strFromU8(entries['project.json']));
  const history = entries[datasetHistoryPath];
  let project = parseProject(history ? { ...manifest, datasetSnapshots: JSON.parse(strFromU8(history)) } : manifest);
  if (modelOnly && (project.samples.length || project.datasetSnapshots?.length || project.tests.length || project.runs.length !== 1 ||
      !project.runs[0].checkpoint || !project.runs[0].preprocess ||
      Object.keys(entries).some(path => path.startsWith('assets/')))) {
    throw new Error('The repository needs a Forge checkpoint package with one model.');
  }
  if (entries['assets/test-rows.json']) {
    const rows = JSON.parse(strFromU8(entries['assets/test-rows.json']));
    if (!rows || typeof rows !== 'object' || Array.isArray(rows)) throw new Error('Saved test inputs are invalid.');
    project = parseProject({ ...project, tests: project.tests.map(test => ({ ...test, row: Object.hasOwn(rows, test.id) ? rows[test.id] : test.row })) });
  }
  const checkpoints: Checkpoint[] = [];
  const runIds = new Set(project.runs.map(run => run.id));
  for (const [path, data] of Object.entries(entries)) {
    const matched = /^runs\/([\w-]+)\/(\d+)\/checkpoint\.json$/.exec(path);
    if (!matched) continue;
    if (!runIds.has(matched[1]) || data.byteLength > 6 * 1024 ** 2) throw new Error('A checkpoint does not belong to a known run.');
    const meta = parseCheckpoint(JSON.parse(strFromU8(data)));
    const weights = entries[`runs/${matched[1]}/${matched[2]}/weights.bin`];
    const expected = meta.specs.reduce((total, spec) => total + spec.shape.reduce((size, side) => size * side, 1) * (spec.dtype === 'bool' ? 1 : 4), 0);
    if (meta.runId !== matched[1] || meta.epoch !== Number(matched[2]) || !weights || weights.length !== expected) throw new Error('A checkpoint has missing or inconsistent weights.');
    checkpoints.push({ ...meta, weights: new Uint8Array(weights).buffer });
  }
  for (const run of project.runs) {
    if (run.checkpoint && !checkpoints.some(cp => cp.runId === run.id && cp.epoch === run.checkpoint)) throw new Error(`Run “${run.name}” is missing its last checkpoint.`);
    if (run.bestEpoch && !checkpoints.some(cp => cp.runId === run.id && cp.epoch === run.bestEpoch)) throw new Error(`Run “${run.name}” is missing its best checkpoint.`);
  }
  return { project, checkpoints, entries };
}

export async function importBundle(file: Blob, progress?: (message: string) => void, modelOnly = false, limit = maximum + 4 * 1024 ** 2): Promise<Project> {
  if (file.size > limit) throw new Error('The project backup exceeds the import budget.');
  const { project, checkpoints, entries } = readBundle(new Uint8Array(await file.arrayBuffer()), modelOnly, limit);
  const runMap = new Map(project.runs.map(run => [run.id, uid()]));
  let index = 0;
  const assets = projectAssets(project);
  for (const [hash, mime] of assets) {
    progress?.(`Verifying example ${++index} of ${assets.size}`);
    const bytes = entries[`assets/${hash}`];
    if (!bytes || bytes.length > 18 * 1024 ** 2 || await digest(new Uint8Array(bytes).buffer) !== hash) throw new Error('An asset is missing or failed its integrity check.');
    const blob = new Blob([new Uint8Array(bytes)], { type: mime });
    if (mime.startsWith('image/')) {
      if ((await encodedImage(blob)).type !== mime) throw new Error('A backup image has an invalid file type.');
    } else if (mime === 'audio/wav') {
      await readClip(blob);
    } else if (mime === 'text/plain' && project.task === 'text-classification') {
      cleanText(await blob.text());
    } else if (mime === 'application/json') {
      const row = JSON.parse(await blob.text());
      if (!Array.isArray(row) || row.length !== project.columns.length || !row.every(cell => typeof cell === 'string')) throw new Error('The backup contains an invalid table row.');
    } else throw new Error('The backup contains an unsupported asset type.');
  }
  for (const [hash, mime] of assets) await putAsset(new Blob([new Uint8Array(entries[`assets/${hash}`])], { type: mime }), hash);
  const now = new Date().toISOString();
  const restored: Project = { ...project, id: uid(), archived: false, updatedAt: now,
    runs: project.runs.map(run => ({
      ...run, id: runMap.get(run.id)!,
      forkedFrom: run.forkedFrom && { ...run.forkedFrom, runId: runMap.get(run.forkedFrom.runId) ?? run.forkedFrom.runId },
    })),
  };
  await db.transaction('rw', db.projects, db.checkpoints, async () => {
    await db.checkpoints.bulkAdd(checkpoints.map(checkpoint => ({ ...checkpoint, runId: runMap.get(checkpoint.runId)! })));
    await db.projects.add(restored);
  });
  return restored;
}

export function recipeLink(project: Project) {
  const bytes = json({ version: 1, name: project.name, task: project.task, labels: project.labels, model: project.model, config: project.config, augment: project.augment, graph: project.graph });
  const packed = zipSync({ 'recipe.json': bytes }, { level: 6 });
  const code = btoa(String.fromCharCode(...packed)).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '');
  const url = new URL('./', location.href);
  url.hash = `recipe=${code}`;
  if (url.href.length > 16_000) throw new Error('This recipe is too large for a share link. Download the project backup.');
  return url.href;
}

export function projectFromRecipe(code: string) {
  if (!/^[A-Za-z0-9_-]{1,16000}$/.test(code)) throw new Error('This recipe link is invalid or too large.');
  const packed = Uint8Array.from(atob(code.replaceAll('-', '+').replaceAll('_', '/')), char => char.charCodeAt(0));
  const files = unzipSync(packed, { filter: file => file.name === 'recipe.json' && file.originalSize < 80_000 });
  if (!files['recipe.json']) throw new Error('The recipe link contains no readable recipe.');
  const recipe = parseRecipe(JSON.parse(strFromU8(files['recipe.json'])));
  const { name, task, labels, model, config, augment, graph } = recipe;
  return { ...createProject(name, task), labels, model, config, augment, graph };
}

export function reproducibility(project: Project, run: Project['runs'][number]) {
  return {
    forgeVersion: APP_VERSION, task: run.task, labels: run.labels, model: run.model, settings: run.config, preprocessing: run.preprocess,
    augmentation: run.augment, datasetHash: run.datasetHash, artifacts: { checkpoint: run.bestEpoch ?? run.checkpoint, backend: run.backend },
    recordedAt: run.createdAt, metrics: run.metrics, run: run.name, project: project.name, assignment: project.assignment, forkedFrom: run.forkedFrom,
  };
}
