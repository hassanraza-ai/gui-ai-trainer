import { createServer } from 'node:http';
import { readFile, writeFile } from 'node:fs/promises';
import { once } from 'node:events';
import { chromium } from '@playwright/test';

const files = new Map([
  ['/benchmark.mjs', [new URL('./benchmark.mjs', import.meta.url), 'text/javascript']],
  ['/tiny-cnn.wgsl', [new URL('./tiny-cnn.wgsl', import.meta.url), 'text/plain']],
  ['/tf-runtime.mjs', [new URL('../../node_modules/@tensorflow/tfjs/dist/tf.fesm.min.js', import.meta.url), 'text/javascript']],
]);
const server = createServer(async (request, response) => {
  try {
    if (request.url === '/') {
      response.writeHead(200, { 'Content-Type': 'text/html' });
      response.end('<!doctype html><meta charset="utf-8"><script type="module" src="/benchmark.mjs"></script>');
      return;
    }
    const file = files.get(request.url);
    if (!file) { response.writeHead(404).end(); return; }
    const [path, type] = file;
    const data = await readFile(path);
    response.writeHead(200, { 'Content-Type': type }).end(data);
  } catch (error) { response.writeHead(500).end(error.message); }
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');
let browser;
try {
  const mode = process.env.FORGE_WEBGPU_ADAPTER ?? 'default';
  const settings = mode === 'software' ? ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'] :
    mode === 'vulkan' ? ['--enable-unsafe-webgpu', '--use-angle=vulkan'] : [];
  browser = await chromium.launch({
    headless: true, args: settings,
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE || undefined,
  });
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => typeof window.forgeWebGPU === 'function');
  const result = await page.evaluate(() => window.forgeWebGPU());
  const { native, cpu, webgl, configuration } = result;
  const summarize = ({ gradients: _gradients, ...report }) => report;
  const maxDifference = (a, b) => Math.max(...a.map((item, index) => Math.abs(item - b[index])));
  if (native.gradients) {
    const gradientError = maxDifference(native.gradients, cpu.gradients);
    if (gradientError > 1e-5 || Math.abs(native.loss - cpu.loss) > 1e-5 || Math.abs(native.lastLoss - cpu.lastLoss) > 1e-5) {
      throw new Error(`WebGPU training disagrees with TensorFlow.js CPU (gradient error ${gradientError}).`);
    }
  } else if (process.env.FORGE_WEBGPU_REQUIRED === '1') throw new Error(native.unavailable);
  if (process.argv[2]) await writeFile(process.argv[2], JSON.stringify({ ...result, mode }));
  console.log(JSON.stringify({
    mode, configuration, native: summarize(native), cpu: summarize(cpu), webgl: summarize(webgl),
    maxGradientError: native.gradients ? maxDifference(native.gradients, cpu.gradients) : undefined,
  }, null, 2));
} finally {
  await browser?.close();
  server.close();
}
