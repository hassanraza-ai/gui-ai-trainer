#!/usr/bin/env -S node --import tsx
import { writeFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { parseArgs } from 'node:util';
import { parseProject } from '../src/data/schema';
import { createProject, errorMessage, outputSize } from '../src/domain';
import { inspectModel, runInput } from '../src/ml/spec';
import { toOnnx } from '../src/ml/onnx';
import { addDataset, loadProject, verifiedAssets } from './cli/data';
import { stageLfsBackup } from './cli/lfs';
import { publishReleaseModel } from './cli/release';
import { supportedTasks, train } from './cli/train';
import { crossValidate } from './cli/cross-validation';

const usage = `Forge CLI
  forja init <name> [--task image-classification|tabular-classification|tabular-regression] [--target column] [--output project.json]
  forja train --project project.json --data ./images [--epochs 15] [--output trained.forja]
  forja train --project trained.forja [--epochs 15] [--output retrained.forja]
  forja cross-validate --project trained.forja [--folds 5] [--epochs 15] [--output cross-validation.json]
  forja validate --project trained.forja
  forja lfs-stage --project trained.forja --repo ./experiment
  forja export --project trained.forja --format onnx [--output model.onnx]
  forja publish-release --model model.onnx --repo owner/repository --tag v1.0.0

Image folders contain one PNG/JPEG subfolder per label. Tabular projects accept CSV, TSV, JSONL, and Parquet.`;

async function main(argv: string[]) {
  const [command, ...args] = argv;
  if (!command || command === '--help' || args.includes('--help')) { console.log(usage); return; }
  const commandOptions: Record<string, string[]> = {
    init: ['task', 'target', 'output'],
    train: ['project', 'data', 'target', 'epochs', 'output'],
    'cross-validate': ['project', 'data', 'target', 'epochs', 'folds', 'output'],
    validate: ['project'],
    export: ['project', 'format', 'output'],
    'lfs-stage': ['project', 'repo'],
    'publish-release': ['model', 'repo', 'tag'],
  };
  if (!Object.hasOwn(commandOptions, command)) throw new Error(`Unknown command: ${command}\n${usage}`);
  const { values, positionals } = parseArgs({
    args, allowPositionals: command === 'init',
    options: Object.fromEntries(commandOptions[command].map(name => [name, { type: 'string' }])),
  });
  if (command === 'publish-release') {
    if (!values.model || !values.repo || !values.tag) throw new Error('Pass --model, --repo and --tag to publish a release asset.');
    const release = await publishReleaseModel(values.model, values.repo, values.tag);
    console.log(`Uploaded model to ${release}`);
    return;
  }
  if (command === 'init') {
    const [name, extra] = positionals;
    const task = supportedTasks.find(candidate => candidate === (values.task ?? 'image-classification'));
    if (!name?.trim() || extra) throw new Error('Provide one project name.');
    if (!task) throw new Error(`Supported training tasks: ${supportedTasks.join(', ')}.`);
    const project = parseProject({ ...createProject(name.trim(), task), target: values.target ?? '' });
    const output = values.output ?? 'project.json';
    await writeFile(output, JSON.stringify(project, null, 2) + '\n', { flag: 'wx' });
    console.log(`Created ${output}`);
    return;
  }

  if (command === 'lfs-stage') {
    if (!values.project || !values.repo) throw new Error('Pass --project and --repo to stage a Forge backup in Git LFS.');
    const archive = await stageLfsBackup(values.project, values.repo);
    console.log(`Staged ${archive} with Git LFS in ${values.repo}`);
    return;
  }

  const projectPath = values.project ?? (command === 'export' ? 'trained.forja' : 'project.json');
  const loaded = await loadProject(projectPath);
  const { checkpoints } = loaded;
  let { project } = loaded;
  if (command === 'validate') {
    const assets = await verifiedAssets(projectPath, loaded);
    let exports = 0;
    for (const run of project.runs) {
      const checkpoint = checkpoints.find(item => item.runId === run.id && item.epoch === (run.bestEpoch ?? run.checkpoint));
      if (!checkpoint || !run.preprocess) continue;
      const spatial = run.preprocess.kind === 'detection' || run.preprocess.kind === 'segmentation' ? run.preprocess.kind : undefined;
      const shape = inspectModel(run.model, runInput(run), outputSize(run.task, run.labels), 1, spatial);
      if (shape.error) throw new Error(`Run ${run.name} cannot be exported: ${shape.error}`);
      if (run.preprocess.kind === 'table' || (run.preprocess.kind === 'image' && !run.preprocess.backbone)) {
        toOnnx(run, checkpoint);
        exports++;
      }
    }
    if (!loaded.entries && project.runs.some(run => run.checkpoint)) throw new Error('Validate the .forja backup to check checkpoint files.');
    console.log(`Valid project ${project.name}, ${assets.size} verified assets, ${exports} CLI ONNX exports validated.`);
    return;
  }

  if (command === 'train' || command === 'cross-validate') {
    if (!supportedTasks.some(task => task === project.task)) throw new Error(`CLI training supports ${supportedTasks.join(', ')}.`);
    if (values.target !== undefined && !values.data) throw new Error('Use --target with --data when importing a new table.');
    const epochs = values.epochs === undefined ? project.config.epochs : Number(values.epochs);
    project = parseProject({ ...project, target: values.target ?? project.target, config: { ...project.config, epochs, backend: 'cpu' } });
    let assets;
    if (values.data) ({ project, assets } = await addDataset(project, values.data));
    else assets = await verifiedAssets(projectPath, loaded);
    if (command === 'cross-validate') {
      const report = await crossValidate(project, assets, Number(values.folds ?? 5));
      const output = values.output ?? 'cross-validation.json';
      await writeFile(output, JSON.stringify(report, null, 2) + '\n', { flag: 'wx' });
      console.log(`Saved ${output}`);
      return;
    }
    if (!loaded.entries && project.runs.some(run => run.checkpoint)) throw new Error('Provide a .forja backup to preserve existing checkpoints.');
    const output = values.output ?? 'trained.forja';
    await writeFile(output, await train(project, assets, checkpoints), { flag: 'wx' });
    console.log(`Saved ${output}`);
    return;
  }

  if (values.format !== 'onnx') throw new Error('Pass --format onnx.');
  const run = project.runs.find(candidate => candidate.checkpoint && candidate.preprocess);
  if (!run || !run.preprocess) throw new Error('The project has no trained checkpoint.');
  if (run.preprocess.kind !== 'table' && (run.preprocess.kind !== 'image' || run.preprocess.backbone)) throw new Error('Use Ship in the editor to export models with external encoders and specialized tasks.');
  const checkpoint = checkpoints.find(candidate => candidate.runId === run.id && candidate.epoch === (run.bestEpoch ?? run.checkpoint));
  if (!checkpoint) throw new Error('Pass the .forja backup containing the checkpoint.');
  const output = values.output ?? 'model.onnx';
  await writeFile(output, toOnnx(run, checkpoint), { flag: 'wx' });
  console.log(`Exported ${basename(output)} from ${run.name}, epoch ${checkpoint.epoch}`);
}

main(process.argv.slice(2)).catch(error => {
  console.error(errorMessage(error));
  process.exitCode = 1;
});
