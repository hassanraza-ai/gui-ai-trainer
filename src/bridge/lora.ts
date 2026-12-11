import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate';
import { z } from 'zod';
import { seeded } from '../data/dataset';
import { digest } from '../data/db';
import runner from './train_lora.py?raw';
import ggufRunner from './lora_gguf.py?raw';

export const loraModel = 'HuggingFaceTB/SmolLM2-135M-Instruct';
export const loraRevision = '12fd25f77366fa6b3b4b768ec3050bf629380bac';
const requirements = ['transformers==4.57.6', 'peft==0.18.0', 'accelerate>=1.6,<2'];
const ggufRequirements = [...requirements, 'mistral-common>=1.8.3,<2', 'sentencepiece>=0.2,<0.3', 'protobuf>=4.21,<7'];
const limit = 4 * 1024 ** 2;
const row = z.object({
  prompt: z.string().trim().min(1).max(8000),
  completion: z.string().trim().min(1).max(8000),
  split: z.enum(['train', 'val', 'test']).optional(),
});
const settings = z.object({
  steps: z.int().min(1).max(2000), rank: z.int().min(2).max(32), maxTokens: z.int().min(64).max(1024),
  seed: z.int().min(0).max(2147483600), learningRate: z.number().min(0.000001).max(0.01),
});
export type LoraSettings = z.infer<typeof settings>;
export type LoraRow = z.infer<typeof row>;

export async function readLoraDataset(file: File) {
  if (file.size > limit) throw new Error('Choose a JSONL file of at most 4 MB.');
  const items = (await file.text()).split(/\r?\n/).flatMap((line, index) => {
    if (!line.trim()) return [];
    try { return [row.parse(JSON.parse(line))]; }
    catch { throw new Error(`Line ${index + 1} needs prompt and completion strings and an optional train, val or test split.`); }
  });
  if (items.length < 3 || items.length > 2500) throw new Error('Include 3 to 2,500 prompt and completion examples.');
  const grouped = new Set(items.map(item => item.prompt));
  if (grouped.size !== items.length) throw new Error('Use a unique prompt on every line to keep duplicates out of validation.');
  if (items.some(item => item.split) && items.some(item => !item.split)) throw new Error('Specify a split on every line, or omit it from each line.');
  return items;
}

export function splitLoraDataset(rows: LoraRow[], seed: number) {
  if (rows[0]?.split) return rows;
  const random = seeded(seed);
  const order = rows.slice();
  for (let index = order.length - 1; index > 0; index--) {
    const other = Math.floor(random() * (index + 1));
    [order[index], order[other]] = [order[other], order[index]];
  }
  const validation = Math.min(100, Math.max(1, Math.round(order.length * 0.15)));
  return order.map((item, index): LoraRow => ({ ...item, split: index < validation ? 'val' : 'train' }));
}

export async function loraJob(rows: LoraRow[], config: LoraSettings) {
  if (rows.filter(item => item.split === 'train').length < 2) throw new Error('Include at least two training examples.');
  const validation = rows.filter(item => item.split === 'val').length;
  if (!validation || validation > 100) throw new Error('Include one to 100 validation examples.');
  const data = strToU8(rows.filter(item => item.split !== 'test').map(item => JSON.stringify(item)).join('\n'));
  if (data.byteLength > limit) throw new Error('The combined training and validation data must fit in 4 MB.');
  const job = {
    format: 'forge-lora-job', version: 1, model: loraModel, revision: loraRevision,
    datasetHash: await digest(Uint8Array.from(data).buffer), ...settings.parse(config),
  };
  return new Uint8Array(zipSync({
    'job.json': strToU8(JSON.stringify(job, null, 2)), 'dataset.jsonl': data,
    'train_lora.py': strToU8(runner),
    'requirements.txt': strToU8(['torch', ...requirements, ''].join('\n')),
  }));
}

export function loraNotebook() {
  const lines = (source: string) => source.match(/[^\n]*\n|[^\n]+$/g) ?? [];
  const code = (source: string) => ({ cell_type: 'code', metadata: {}, source: lines(source), execution_count: null, outputs: [] });
  return JSON.stringify({
    nbformat: 4, nbformat_minor: 0, metadata: {
      colab: { name: 'Forge LoRA' }, accelerator: 'GPU',
      kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
    }, cells: [
      { cell_type: 'markdown', metadata: {}, source: lines('# Forge LoRA fine-tuning\n\nChoose a GPU runtime if available. The file chooser sends the training and validation examples in your job to Colab. Run the cells in order to download PEFT adapter weights and a validation report.') },
      code(`%pip install -q ${requirements.map(item => JSON.stringify(item)).join(' ')}\n`),
      code(['from google.colab import files', 'from pathlib import Path', 'uploaded = files.upload()',
        'if len(uploaded) != 1 or not next(iter(uploaded)).endswith(".forge-lora"):', '    raise ValueError("Choose one Forge LoRA job.")',
        'job = Path("project.forge-lora")', 'job.write_bytes(next(iter(uploaded.values())))', 'del uploaded',
      ].join('\n')),
      code(['import os', 'import subprocess', 'import sys',
        'os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"',
        `Path("train_lora.py").write_text(${JSON.stringify(runner)}, encoding="utf-8")`,
        'subprocess.run([sys.executable, "train_lora.py", str(job)], check=True)',
      ].join('\n')),
      code('files.download("forge-lora-result.zip")\n'),
    ],
  }, null, 2);
}

export function ggufNotebook() {
  const code = (source: string) => ({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: [source] });
  const filename = 'forge-model-Q8_0.gguf';
  return JSON.stringify({
    nbformat: 4, nbformat_minor: 0, metadata: {
      colab: { name: 'Forge GGUF conversion' }, kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
    }, cells: [
      { cell_type: 'markdown', metadata: {}, source: ['# Merge a Forge LoRA adapter into a GGUF model\n\nUpload the adapter ZIP from Forge LoRA. This notebook downloads the pinned base model, merges the adapter, and converts the result to Q8_0 GGUF. A CPU runtime is sufficient.'] },
      code(`%pip install -q ${ggufRequirements.map(item => JSON.stringify(item)).join(' ')}\n`),
      code([
        'from google.colab import files', 'from pathlib import Path', 'import sys', 'import subprocess',
        'uploaded = files.upload()',
        'if len(uploaded) != 1 or not next(iter(uploaded)).endswith(".zip"):',
        '    raise ValueError("Choose one Forge adapter ZIP.")',
        'adapter = Path("forge-adapter.zip")',
        'adapter.write_bytes(next(iter(uploaded.values())))', 'del uploaded',
        `Path("lora_gguf.py").write_text(${JSON.stringify(ggufRunner)}, encoding="utf-8")`,
        `Path("${filename}").unlink(missing_ok=True)`,
        `subprocess.run([sys.executable, "lora_gguf.py", str(adapter), "--output", "${filename}"], check=True)`,
      ].join('\n')),
      code(`files.download("${filename}")\n`),
    ],
  }, null, 2);
}

const metrics = z.object({
  format: z.literal('forge-lora-result'), version: z.literal(1), model: z.literal(loraModel), revision: z.literal(loraRevision),
  datasetHash: z.string().regex(/^[0-9a-f]{64}$/),
  device: z.enum(['cpu', 'cuda']), steps: z.int().positive().max(2000),
  rank: z.int().min(2).max(32), seed: z.int().nonnegative().max(2147483600),
  trainCount: z.int().min(2).max(2500), validationCount: z.int().min(1).max(100),
  losses: z.array(z.number().nonnegative()).min(1).max(2000),
  baselineValidationLoss: z.number().nonnegative(), validationLoss: z.number().nonnegative(), trainableParameters: z.int().positive(),
}).refine(report => report.losses.length === report.steps);
export type LoraMetrics = z.infer<typeof metrics>;

export async function readLoraReport(file: File) {
  if (file.size > 32 * 1024 ** 2) throw new Error('The adapter archive exceeds 32 MB.');
  try {
    const decoded = unzipSync(new Uint8Array(await file.arrayBuffer()), { filter: header => header.name === 'metrics.json' && header.originalSize < 128 * 1024 });
    return metrics.parse(JSON.parse(strFromU8(decoded['metrics.json'])));
  } catch { throw new Error('Choose a valid Forge LoRA result archive.'); }
}
