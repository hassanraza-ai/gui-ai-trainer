import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { promisify } from 'node:util';
import { expect, test, type Download } from '@playwright/test';
import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate';

const save = (file: Download, path: string) => file.saveAs(path).then(() => path);

test('packages a private LoRA dataset and imports the adapter training report', async ({ page }, testInfo) => {
  test.setTimeout(360_000);
  await page.goto('./');
  await page.getByRole('button', { name: 'LoRA fine-tuning' }).click();
  const dialog = page.getByRole('dialog', { name: 'LoRA fine-tuning' });
  const rows = [
    { prompt: 'Write a label for an amber rectangle.', completion: 'Amber rectangle', split: 'train' },
    { prompt: 'Write a label for a blue triangle.', completion: 'Blue triangle', split: 'train' },
    { prompt: 'Write a label for a green circle.', completion: 'Green circle', split: 'val' },
    { prompt: 'A held-out prompt.', completion: 'This answer stays local.', split: 'test' },
  ];
  await dialog.getByLabel('Training dataset (JSONL)').setInputFiles({
    name: 'examples.jsonl', mimeType: 'application/x-ndjson',
    buffer: Buffer.from(rows.map(item => JSON.stringify(item)).join('\n')),
  });
  await expect(dialog.getByText('2 training · 1 validation · 1 held-out')).toBeVisible();
  const steps = dialog.getByRole('spinbutton', { name: 'Steps', exact: true });
  await steps.fill('2');
  await steps.press('Tab');

  const wantedJob = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download training job' }).click();
  const job = await save(await wantedJob, testInfo.outputPath('test.forge-lora'));
  const files = unzipSync(new Uint8Array(await readFile(job)));
  const packed = strFromU8(files['dataset.jsonl']);
  expect(packed.split('\n').map(line => JSON.parse(line))).toEqual(rows.slice(0, 3));
  expect(packed).not.toContain('held-out');
  const manifest = JSON.parse(strFromU8(files['job.json']));
  expect(manifest).toMatchObject({ format: 'forge-lora-job', steps: 2, model: 'HuggingFaceTB/SmolLM2-135M-Instruct' });

  const wantedNotebook = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download Colab notebook' }).click();
  const notebook = await save(await wantedNotebook, testInfo.outputPath('forge-lora.ipynb'));
  expect(JSON.parse(await readFile(notebook, 'utf8')).metadata.accelerator).toBe('GPU');
  const wantedGguf = page.waitForEvent('download');
  await dialog.getByRole('button', { name: 'Download GGUF conversion notebook' }).click();
  const gguf = await save(await wantedGguf, testInfo.outputPath('forge-gguf.ipynb'));
  expect((await readFile(gguf, 'utf8'))).toContain('forge-model-Q8_0.gguf');
  const python = process.env.FORGE_LORA_PYTHON;
  const resultPath = testInfo.outputPath('forge-lora-result.zip');
  if (python) {
    const { stdout } = await promisify(execFile)(python, ['tests/check_lora_notebook.py', notebook, job, resultPath], { timeout: 170_000 });
    expect(stdout).toContain('trained nonzero LoRA adapter weights');
    if (process.env.FORGE_GGUF_TEST === '1') {
      const model = testInfo.outputPath('converted.gguf');
      await promisify(execFile)(python, ['tests/run_bridge_notebook.py', gguf, resultPath, model, 'forge-model-Q8_0.gguf'], { timeout: 160_000, maxBuffer: 10 * 1024 ** 2 });
      const { open } = await import('node:fs/promises');
      const artifact = await open(model);
      try {
        const header = Buffer.alloc(24);
        await artifact.read(header, 0, header.length, 0);
        expect(header.subarray(0, 4).toString('ascii')).toBe('GGUF');
        expect(header.readBigUInt64LE(8)).toBeGreaterThan(50n);
        expect((await artifact.stat()).size).toBeGreaterThan(100_000_000);
      } finally { await artifact.close(); }
    }
    await dialog.getByLabel('Import LoRA result (ZIP)').setInputFiles(resultPath);
  } else {
    const report = {
      ...manifest, format: 'forge-lora-result', device: 'cpu', trainCount: 2, validationCount: 1,
      baselineValidationLoss: 2.4, validationLoss: 1.9, trainableParameters: 1344, losses: [2.3, 1.8],
    };
    await dialog.getByLabel('Import LoRA result (ZIP)').setInputFiles({
      name: 'saved-run.zip', mimeType: 'application/zip',
      buffer: Buffer.from(zipSync({ 'metrics.json': strToU8(JSON.stringify(report)) })),
    });
  }
  await expect(dialog.getByRole('region', { name: 'LoRA training report' })).toContainText('Validation loss after');
  await expect(dialog.getByRole('region', { name: 'LoRA training report' })).toContainText('CPU');
});
