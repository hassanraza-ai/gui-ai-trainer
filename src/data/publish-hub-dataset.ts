import { commit, datasetInfo, listFiles, type CommitOperation } from '@huggingface/hub';
import { getAsset } from './db';
import { datasetHealth, numberValue, readRow } from './dataset';
import { isRegression, type Project } from '../domain';

const paths = { train: 'data/forge/train.jsonl', val: 'data/forge/validation.jsonl' };
const uploadLimit = 24 * 1024 ** 2;
const repositoryPattern = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;

export function canPublishDataset(project: Project) {
  return project.task === 'text-classification' || project.task === 'tabular-classification' || project.task === 'tabular-regression';
}

export async function publishDataset(project: Project, name: string, accessToken: string, license: string, signal: AbortSignal) {
  const repository = name.trim();
  if (!repositoryPattern.test(repository) || repository.includes('..') || repository.includes('--')) {
    throw new Error('Enter an existing dataset repository as owner/dataset.');
  }
  if (!canPublishDataset(project)) throw new Error('Choose a text or tabular project to publish a dataset.');
  if (!/^[a-z0-9.-]{1,32}$/.test(license)) throw new Error('Select a dataset license.');
  const repo = { type: 'dataset' as const, name: repository };
  const testHashes = new Set(project.samples.filter(sample => sample.split === 'test').map(sample => sample.hash));
  const samples = datasetHealth(project).labeled.filter(sample => sample.split !== 'test' && !testHashes.has(sample.hash));
  if (!samples.some(sample => sample.split === 'train')) throw new Error('Add labeled training examples before publishing a dataset.');
  const groups: Record<'train' | 'val', string[]> = { train: [], val: [] };
  let bytes = 0;
  const encoder = new TextEncoder();
  for (const sample of samples) {
    signal.throwIfAborted();
    let record: Record<string, string | number | null>;
    if (project.task === 'text-classification') {
      const label = project.labels.find(item => item.id === sample.labels[0]);
      if (!label) throw new Error('Some text examples are missing a class. Review their labels in Data.');
      record = { text: await (await getAsset(sample.hash)).text(), label: label.name };
    } else {
      const row = await readRow(sample.hash);
      const label = project.labels.find(item => item.id === sample.labels[0]);
      record = Object.fromEntries(project.columns.map((column, i) => {
        const target = column.name === project.target;
        const cell = row[i] ?? '';
        if (target && !isRegression(project.task)) {
          if (!label) throw new Error('A training row is missing its class.');
          return [column.name, label.name];
        }
        return [column.name, column.kind === 'number' || target ? numberValue(cell) ?? null : cell];
      }));
    }
    const line = JSON.stringify(record) + '\n';
    bytes += encoder.encode(line).byteLength;
    if (bytes > uploadLimit) throw new Error('The dataset exceeds the 24 MiB publishing limit.');
    if (sample.split !== 'test') groups[sample.split].push(line);
  }

  const fetchWithSignal: typeof fetch = (input, init) => fetch(input, { ...init, signal });
  const current = await datasetInfo({ name: repository, revision: 'main', accessToken, additionalFields: ['sha'], fetch: fetchWithSignal });
  if (!/^[a-f0-9]{40}$/i.test(current.sha)) throw new Error('Hugging Face did not return the dataset revision.');
  const operations: CommitOperation[] = [{ operation: 'addOrUpdate', path: paths.train, content: new Blob(groups.train, { type: 'application/jsonl' }) }];
  if (groups.val.length) operations.push({ operation: 'addOrUpdate', path: paths.val, content: new Blob(groups.val, { type: 'application/jsonl' }) });
  if (!groups.val.length) {
    for await (const entry of listFiles({ repo, accessToken, revision: current.sha, recursive: true, fetch: fetchWithSignal })) {
      if (entry.type === 'file' && entry.path === paths.val) operations.push({ operation: 'delete', path: entry.path });
    }
  }
  const target = project.task === 'text-classification' ? 'label' : project.target;
  operations.push({ operation: 'addOrUpdate', path: 'forge/dataset-card.md', content: new Blob([
    `# Forge dataset\n\n- Task: ${project.task}\n- Target column: ${JSON.stringify(target)}\n- License selected by publisher: ${license}\n- Training examples: ${groups.train.length}\n- Validation examples: ${groups.val.length}\n\nHeld-out examples and checkpoints stay in the original project.\n`,
  ], { type: 'text/markdown' }) });
  const result = await commit({
    repo, accessToken, operations, branch: 'main', parentCommit: current.sha, abortSignal: signal,
    title: 'Publish Forge dataset', useXet: false, useWebWorkers: false,
  });
  if (!result || !/^[a-f0-9]{40}$/i.test(result.commit.oid)) throw new Error('Hugging Face did not return a commit for this upload.');
  return `https://huggingface.co/datasets/${repository}/tree/${result.commit.oid}/data/forge`;
}
