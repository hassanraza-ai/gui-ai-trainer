import { requiresCustomTransform } from '../ml/spec';
import { strFromU8, strToU8, zipSync } from 'fflate';
import { digest, type Checkpoint } from '../data/db';
import type { Run } from '../domain';
import { detectorAnchors, detectorGrid } from '../detection/encoding';
import { backboneNotices, exportBackbone, textModelFiles } from '../ml/exports';
import { pytorchFiles, pytorchRuntime } from '../ml/pytorch';
import { runInput } from '../ml/spec';
import converter from './convert_edge.py?raw';

export type EdgeTarget = 'tflite' | 'coreml';
const destination = 'forge-edge-model.zip';
const dependencies: Record<EdgeTarget, string[]> = {
  tflite: ['tensorflow==2.19.1', 'safetensors', 'numpy<2'],
  coreml: ['coremltools==9.0', 'safetensors', 'numpy<2'],
};
const lines = (value: string) => value.match(/[^\n]*\n|[^\n]+$/g) ?? [];

export function edgeNotebook(target: EdgeTarget) {
  const title = target === 'tflite' ? 'TensorFlow Lite' : 'Core ML';
  const code = (source: string) => ({ cell_type: 'code', metadata: {}, source: lines(source), execution_count: null, outputs: [] });
  return JSON.stringify({
    nbformat: 4, nbformat_minor: 0,
    metadata: { colab: { name: `Forge ${title} conversion` }, kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' } },
    cells: [
      { cell_type: 'markdown', metadata: {}, source: lines(`# Forge ${title} conversion\n\nRun the cells in order. The file chooser uploads the selected checkpoint package to Colab. A CPU runtime is sufficient. The final cell downloads the converted model, input metadata, and validation report.\n`) },
      code(`%pip install -q ${dependencies[target].map(item => JSON.stringify(item)).join(' ')}\n`),
      code([
        'from pathlib import Path', 'from google.colab import files', 'uploaded = files.upload()',
        'if len(uploaded) != 1 or not next(iter(uploaded)).endswith(".forge-convert"):', '    raise ValueError("Choose one Forge conversion package.")',
        'package = Path("model.forge-convert")', 'package.write_bytes(next(iter(uploaded.values())))', 'del uploaded',
      ].join('\n')),
      code([
        'import subprocess', 'import sys',
        `Path("convert_edge.py").write_text(${JSON.stringify(converter)}, encoding="utf-8")`,
        `Path("forge_model.py").write_text(${JSON.stringify(pytorchRuntime)}, encoding="utf-8")`,
        `subprocess.run([sys.executable, "convert_edge.py", str(package), "--output", "${destination}", "--target", "${target}"], check=True)`,
      ].join('\n')),
      code(`files.download("${destination}")\n`),
    ],
  }, null, 2);
}

export async function createEdgeJob(run: Run, checkpoint: Checkpoint, target: EdgeTarget) {
  if (requiresCustomTransform(run)) throw new Error('Mobile conversion requires preprocessing without a custom table transform.');
  if (!run.preprocess) throw new Error('This checkpoint is missing its preprocessing manifest.');
  const shape = runInput(run);
  const { ['model.py']: _python, ['README.md']: _readme, ['requirements.txt']: _requirements, ...files } = pytorchFiles(run, checkpoint);
  const backbone = await exportBackbone(run);
  const prep = run.preprocess;
  if (backbone) Object.assign(files, { 'backbone.onnx': new Uint8Array(backbone) }, backboneNotices(run));
  if (prep.kind === 'text') Object.assign(files, await textModelFiles());
  const saved = JSON.parse(strFromU8(files['manifest.json']));
  const input = prep.kind === 'pose' ? 'Resize RGB to 224 × 224 without cropping, scale values to [0, 1], and feed spatial_features from backbone.onnx into the mobile model. Read normalized x, y pairs in landmark order.' : prep.kind === 'segmentation' ? 'Resize RGB to 224 × 224 without cropping and scale values to [0, 1]. Pass spatial_features from backbone.onnx into the mobile model. Its flat 28 × 28 mask logits list background first for each pixel.' :
    prep.kind === 'detection' ? `Resize RGB images to 224 × 224 without cropping and scale channels to [0, 1]. Pass the spatial_features output of backbone.onnx to the edge model. The output has ${detectorGrid} × ${detectorGrid} cells and ${detectorAnchors} anchors per cell. Each anchor returns raw objectness, relative center, square-root width and height, and class logits.` :
    prep.kind === 'text' ? 'Run the included MiniLM tokenizer and encoder first. Pass the mean-pooled, L2-normalized 384-value embedding to the edge model.' :
      prep.kind === 'image' && prep.backbone ? 'Center-crop and resize RGB images to 224 × 224, scale channels to [0, 1], and pass the features output of backbone.onnx to the edge model.' :
        prep.kind === 'image' ? `Center-crop and resize RGB images to ${prep.size} × ${prep.size} and scale channels to [0, 1].` :
          prep.kind === 'audio' ? 'Pass a 32 × 64 × 1 Forge log-mel spectrogram. The included Python helper derives it from mono, 16 kHz PCM WAV.' :
            'Encode the table features in the order and format of the preprocessing manifest. Regression output is in the original target units.';
  files['manifest.json'] = strToU8(JSON.stringify({ ...saved, features_only: true, inputShape: [1, ...shape], checkpointEpoch: checkpoint.epoch, input }, null, 2));
  const pairs = await Promise.all(Object.entries(files).map(async ([name, bytes]) => [name, await digest(Uint8Array.from(bytes).buffer)]));
  const instructions = `# Forge edge model\n\n${input}\n\nUse a Float32 input with shape [1, ${shape.join(', ')}]. Class order and preprocessing settings are in manifest.json. validation.json lists the checks performed during conversion.\n`;
  const job = { version: 1, target, shape, sha256: Object.fromEntries(pairs), instructions, checkpoint: checkpoint.epoch };
  return new Uint8Array(zipSync({
    ...files,
    'edge.json': strToU8(JSON.stringify(job, null, 2)),
    'convert_edge.py': strToU8(converter), 'forge_model.py': strToU8(pytorchRuntime),
    'requirements.txt': strToU8(['torch==2.7.0', ...dependencies[target], ''].join('\n')),
    'README.md': strToU8(`# Forge conversion package\n\nOpen the downloaded notebook in Colab and choose this package in its upload cell. For local conversion extract the two Python files and requirements.txt, install the requirements, then run python convert_edge.py model.forge-convert.\n`),
  }, { level: 0 }));
}
