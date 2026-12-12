import { strToU8, zipSync } from 'fflate';
import { db, digest, getAsset } from '../data/db';
import { datasetHash, datasetHealth, readRow } from '../data/dataset';
import { defaultAugment, isAudio, isDetection, isImage, isRegression, isSegmentation, isPose, isText, uid, type Preprocess, type Project } from '../domain';
import { backboneBytes, backbones } from '../ml/backbones';
import { detectionTargets, encodeDetections } from '../detection/encoding';
import { rasterize } from '../segmentation/masks';
import { poseTargets } from '../pose/points';
import { fitTable } from '../ml/preprocess';
import { graphError, projectModelInfo, tableTransformSettings, usesAugmentation } from '../ml/spec';
import audioRuntime from '../audio/forge_spectrum.py?raw';
import textRuntime from '../text/forge_minilm.py?raw';
import { textHashes, textModelBytes } from '../text/format';
import { bridgeRequirements, bridgeRunner } from './notebook';
import type { BridgeJobRecord } from './types';

const archiveLimit = 200 * 1024 ** 2;

export function bridgeDataset(project: Project) {
  const health = datasetHealth(project);
  const included = health.labeled.filter(sample => sample.split !== 'test');
  return {
    samples: included,
    train: health.split.train,
    validation: health.split.val,
    withheld: health.split.test,
    bytes: included.reduce((size, sample) => size + sample.bytes, 0),
  };
}

export async function createJob(project: Project, progress: (message: string) => void) {
  if (tableTransformSettings(project)) throw new Error('Train projects with a custom table transform in the browser.');
  const detection = isDetection(project.task);
  const segmentation = isSegmentation(project.task);
  const pose = isPose(project.task);
  const spatial = detection || segmentation || pose;
  const problem = graphError(project.graph);
  if (problem) throw new Error(problem);
  const dataset = bridgeDataset(project);
  if (dataset.train < 2) throw new Error('Add at least two labeled training examples in Data.');
  if (datasetHealth(project).exactLeaks) throw new Error('Resolve the exact split leak before exporting a job.');
  const train = dataset.samples.filter(sample => sample.split === 'train');
  if (spatial && dataset.samples.length > (detection ? 700 : 350)) throw new Error('Reduce the number of annotated images for this spatial model.');
  if (!isRegression(project.task)) {
    if (project.labels.length > (segmentation ? 16 : pose ? 24 : 128)) throw new Error('This model exceeds its configured class or landmark limit.');
    if (project.labels.length < (spatial || project.task === 'image-multilabel' ? 1 : 2)) throw new Error('Add the classes for your task in Data.');
    const missing = project.labels.find(label => !train.some(sample => sample.labels.includes(label.id)));
    if (missing) throw new Error(`Add training examples for ${missing.name}.`);
  }
  const backbone = spatial ? 'mobilenet-v3-small' : project.model.backbone;
  const text = isText(project.task);
  const size = dataset.bytes + (backbone ? backbones[backbone].bytes : text ? textModelBytes : 0);
  if (size > archiveLimit) throw new Error('This job exceeds 200 MB. Reduce the dataset or export a smaller selection.');

  progress('Preparing training settings…');
  let preprocess: Preprocess;
  if (spatial) preprocess = { kind: detection ? 'detection' : segmentation ? 'segmentation' : 'pose', version: 1 };
  else if (text) preprocess = { kind: 'text', version: 1 };
  else if (isAudio(project.task)) preprocess = { kind: 'audio', version: 1 };
  else if (isImage(project.task)) preprocess = { kind: 'image', size: project.model.imageSize, backbone };
  else {
    const rows = [];
    for (const sample of train) rows.push(await readRow(sample.hash));
    preprocess = fitTable(project, rows);
  }
  const invalid = projectModelInfo(project, preprocess).error;
  if (invalid) throw new Error(invalid);

  const id = uid();
  const run: BridgeJobRecord['run'] = {
    id, name: `Compute Bridge · ${project.name}`.slice(0, 100), notes: '', status: 'completed',
    createdAt: new Date().toISOString(), config: project.config, model: project.model, task: project.task,
    labels: project.labels, augment: !spatial && usesAugmentation(project.graph) ? project.augment : defaultAugment,
    datasetHash: await datasetHash(project), preprocess, metrics: [],
  };
  const entries: Record<string, Uint8Array> = Object.create(null);
  const samples = dataset.samples.map(sample => {
    const { id, hash, labels, split } = sample;
    const record = { id, hash, labels, split };
    if (detection) {
      const boxes = detectionTargets(sample.boxes ?? [], project.labels);
      try { encodeDetections(boxes, project.labels.length); }
      catch (cause) { throw new Error(`Cannot encode “${sample.name}”. ${(cause as Error).message}`); }
      return { ...record, boxes };
    }
    if (segmentation) {
      const mask = rasterize(sample.regions ?? [], project.labels);
      if (sample.regions?.length && !mask.some(Boolean)) throw new Error(`“${sample.name}” has regions smaller than the segmentation grid.`);
      return { ...record, mask };
    }
    return pose ? { ...record, points: poseTargets(sample.keypoints ?? [], project.labels) } : record;
  });
  if (backbone) {
    progress('Adding pretrained weights…');
    if (spatial) {
      const { detectorBackboneBytes } = await import('../detection/spatial');
      entries['backbone.onnx'] = await detectorBackboneBytes(document.baseURI, !detection);
    } else entries['backbone.onnx'] = new Uint8Array(await backboneBytes(backbone));
    const { backboneNotices } = await import('../ml/exports');
    Object.assign(entries, backboneNotices(run));
  }
  entries['job.json'] = strToU8(JSON.stringify({
    version: 1, jobId: id, run, samples, columns: project.columns.map(column => column.name), target: project.target,
    backboneHash: spatial ? await digest(Uint8Array.from(entries['backbone.onnx']).buffer) : backbone ? backbones[backbone].sha256 : undefined,
    textHashes: text ? textHashes : undefined,
  }));
  entries['train_forge.py'] = strToU8(bridgeRunner);
  if (isAudio(project.task)) entries['forge_spectrum.py'] = strToU8(audioRuntime);
  if (text) entries['forge_minilm.py'] = strToU8(textRuntime);
  entries['requirements.txt'] = strToU8(bridgeRequirements);
  entries['README.md'] = strToU8('Keep this package intact for Google Colab. For local training, extract the Python files and requirements.txt, install the dependencies, and run python train_forge.py <path to this package>. Import the .forge-result file from the Train tab of the original Forge project.\n');

  let index = 0;
  let packed = 0;
  for (const sample of dataset.samples) {
    const path = `assets/${sample.hash}`;
    if (entries[path]) continue;
    const asset = await getAsset(sample.hash);
    packed += asset.size;
    if (packed > archiveLimit - (size - dataset.bytes)) throw new Error('This job exceeds the 200 MB archive limit.');
    entries[path] = new Uint8Array(await asset.arrayBuffer());
    if (++index % 10 === 0) progress(`Packing example ${index} of ${dataset.samples.length}…`);
  }
  if (text) {
    progress('Adding pretrained MiniLM…');
    const { textModelFiles } = await import('../ml/exports');
    Object.assign(entries, await textModelFiles());
  }
  const bytes = new Uint8Array(zipSync(entries, { level: 0 }));
  if (bytes.byteLength > archiveLimit) throw new Error('The finished training package exceeds 200 MB.');
  await db.bridgeJobs.add({ id, projectId: project.id, run });
  return bytes;
}
