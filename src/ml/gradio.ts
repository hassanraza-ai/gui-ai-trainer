import { requiresCustomTransform } from './spec';
import { strToU8, zipSync } from 'fflate';
import type { Checkpoint } from '../data/db';
import type { Project, Run } from '../domain';
import { detectorAnchors, detectorGrid, detectorImageSize } from '../detection/encoding';
import { maskGrid } from '../segmentation/masks';
import { backboneNotices, completeOnnx, textModelFiles } from './exports';
import app from './gradio_app.py?raw';
import spectrum from '../audio/forge_spectrum.py?raw';
import minilm from '../text/forge_minilm.py?raw';

const version = '6.33.0';

export async function gradioDemo(project: Pick<Project, 'name'>, run: Run, checkpoint: Checkpoint) {
  if (requiresCustomTransform(run)) throw new Error('Use the Forge project backup to share a runnable model with its custom table transform.');
  return gradioZip(project.name, run, await completeOnnx(run, checkpoint));
}

export async function gradioZip(title: string, run: Run, model: Uint8Array) {
  if (!run.preprocess) throw new Error('This checkpoint is missing its preprocessing manifest.');
  const kind = run.preprocess.kind;
  const files: Record<string, Uint8Array> = {
    ...backboneNotices(run),
    'model.onnx': model, 'app.py': strToU8(app),
    'model.json': strToU8(JSON.stringify({
      title, task: run.task, labels: run.labels.map(item => item.name), colors: run.labels.map(item => item.color),
      preprocessing: run.preprocess,
      pose: kind === 'pose' ? { size: detectorImageSize } : undefined,
      segmentation: kind === 'segmentation' ? { size: detectorImageSize, grid: maskGrid } : undefined,
      detector: kind === 'detection' ? { size: detectorImageSize, grid: detectorGrid, anchors: detectorAnchors } : undefined,
    }, null, 2)),
    'requirements.txt': strToU8([`gradio==${version}`, 'onnxruntime', 'numpy', 'Pillow', ...(kind === 'text' ? ['tokenizers'] : []), ''].join('\n')),
    'README.md': strToU8([
      '---', `title: ${JSON.stringify(title)}`, 'sdk: gradio', `sdk_version: "${version}"`, 'python_version: "3.12"', 'app_file: app.py', '---',
      '', '# Forge model demo', '',
      'For local use, install the dependencies with `python -m pip install -r requirements.txt` and run `python app.py`.',
      '', 'For Hugging Face Spaces, create a Gradio Space and upload these files to the root of the repository.',
      'The package contains the inference model and label names. Hosted demos process inputs on the server that runs the app.', '',
    ].join('\n')),
  };
  if (kind === 'audio') files['forge_spectrum.py'] = strToU8(spectrum);
  if (kind === 'text') Object.assign(files, await textModelFiles(), { 'forge_minilm.py': strToU8(minilm) });
  return new Uint8Array(zipSync(files, { level: 0 }));
}
