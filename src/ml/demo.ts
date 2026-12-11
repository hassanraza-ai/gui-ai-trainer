import { strToU8, zipSync } from 'fflate';
import ortUrl from 'onnxruntime-web/wasm?url';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import ortModuleUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import tfjsUrl from '@tensorflow/tfjs/dist/tf.fesm.min.js?url';
import ortLicense from '../../public/backbones/onnxruntime-LICENSE.txt?raw';
import embed from './embed.mjs?raw';
import decode from '../detection/decode.mjs?raw';
import { maskGrid } from '../segmentation/masks';
import { detectorImageSize } from '../detection/encoding';
import { safeFilename } from '../data/download';
import type { Project } from '../domain';

const css = `body{color:#f5efe4;background:#151412;font:16px system-ui,sans-serif;margin:0;padding:22px}main{max-width:680px;margin:40px auto;background:#201e1a;border:1px solid #54483a;border-radius:12px;padding:22px}h1{margin:0;color:#ffbc72}form{display:grid;gap:12px;margin-top:18px}label{display:grid;gap:4px}input,select,textarea,button{font:inherit;padding:8px;border-radius:6px;border:1px solid #685848;background:#28251f;color:inherit}button{width:max-content;background:#ffbc72;color:#22160c;cursor:pointer}output{display:block;white-space:pre-wrap;margin-top:15px}img{display:block;max-width:100%;max-height:320px;margin-top:12px}`;
const palette = `html[data-theme=light] body{color:#2b2723;background:#f5efe4}html[data-theme=light] main{background:#fff;border-color:#796955}html[data-theme=light] h1{color:#814914}html[data-theme=light] :is(input,select,textarea){background:#fff;color:#2b2723}@media(prefers-color-scheme:light){html[data-theme=auto] body{color:#2b2723;background:#f5efe4}html[data-theme=auto] main{background:#fff;border-color:#796955}html[data-theme=auto] h1{color:#814914}html[data-theme=auto] :is(input,select,textarea){background:#fff;color:#2b2723}}`;
const js = `/* Forge static playground */
import * as tf from './tf-runtime.js';
const form = document.querySelector('form');
const feedback = document.querySelector('output');
const preview = document.querySelector('img');
const button = document.querySelector('button');
const query = new URLSearchParams(location.search);
const theme = query.get('theme');
if (['light', 'dark', 'auto'].includes(theme)) document.documentElement.dataset.theme = theme;
let captured;
const setup = Promise.all(['settings.json','preprocess.json'].map(async path => {
  const response = await fetch(path);
  if (!response.ok) throw new Error('Could not load demo settings.');
  return response.json();
})).then(async ([settings, prep]) => {
  document.title = settings.name;
  document.querySelector('h1').textContent = settings.name;
  document.querySelector('p').textContent = settings.description || 'Choose an input and run the model.';
  const controls = new Map();
  const spatial = ['detection','segmentation','pose'].includes(prep.kind);
  function field(name, node) {
    const label = document.createElement('label');
    label.append(name, node);
    form.insertBefore(label, button);
    return node;
  }
  if (prep.kind === 'text') {
    const input = document.createElement('textarea');
    input.required = true; input.rows = 6; input.maxLength = 8000;
    controls.set('text', field('Text to classify', input));
  } else if (prep.kind === 'audio') {
    const input = document.createElement('input');
    input.type = 'file'; input.accept = 'audio/*'; input.required = true;
    controls.set('clip', field('Input audio clip', input));
  } else if (prep.kind === 'image' || spatial) {
    const input = document.createElement('input');
    input.type = 'file'; input.accept = 'image/*'; input.required = true;
    controls.set('image', field('Input image', input));
    input.addEventListener('change', () => { captured = undefined; input.required = true; });
    if (query.get('input') === 'webcam') {
      const camera = document.createElement('button');
      camera.type = 'button';
      camera.textContent = 'Use camera';
      form.insertBefore(camera, button);
      const video = document.createElement('video');
      video.hidden = true;
      video.autoplay = true; video.muted = true; video.playsInline = true;
      video.setAttribute('aria-label', 'Camera preview');
      form.insertBefore(video, camera);
      let stream;
      function closeCamera() {
        stream?.getTracks().forEach(track => track.stop());
        stream = undefined; video.srcObject = null; video.hidden = true;
        camera.textContent = 'Use camera';
      }
      addEventListener('pagehide', closeCamera);
      camera.addEventListener('click', async () => {
        camera.disabled = true;
        try {
          if (!stream) {
            stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
            video.srcObject = stream;
            video.hidden = false;
            camera.textContent = 'Capture frame';
          } else if (video.videoWidth) {
            const frame = document.createElement('canvas');
            frame.width = video.videoWidth; frame.height = video.videoHeight;
            frame.getContext('2d').drawImage(video, 0, 0);
            captured = await new Promise(resolve => frame.toBlob(resolve, 'image/png'));
            closeCamera();
            if (!captured) throw new Error('Could not capture a camera frame.');
            input.required = false;
            feedback.textContent = 'Camera frame ready.';
          }
        } catch (error) {
          closeCamera();
          feedback.textContent = error.message || 'Camera access failed.';
        } finally { camera.disabled = false; }
      });
    }
  } else {
    for (const feature of prep.features) {
      const node = document.createElement(feature.kind === 'number' ? 'input' : 'select');
      if (feature.kind === 'number') { node.type = 'number'; node.step = 'any'; node.placeholder = feature.mean.toFixed(2); }
      else {
        for (const text of ['', ...feature.values]) {
          const option = document.createElement('option');
          option.value = text; option.textContent = text || 'Unknown / missing'; node.append(option);
        }
      }
      controls.set(feature.name, field(feature.name, node));
    }
  }
  const model = prep.backbone || spatial ? undefined : await tf.loadLayersModel(new URL('model.json', location.href).href);
  let ort, session, encodeText;
  if (prep.backbone || spatial || prep.kind === 'text') {
    ort = await import('./ort-runtime.mjs');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = {
      wasm: new URL('./ort.wasm', location.href).href,
      mjs: new URL('./ort-wasm.mjs', location.href).href,
    };
    if (prep.kind === 'text') {
      const [{ Tokenizer }, { embedText, textTokens }, config, encoder] = await Promise.all([
        import('./tokenizers.mjs'), import('./forge-embedding.mjs'), fetch('minilm-v1-tokenizer.json').then(response => response.json()),
        ort.InferenceSession.create(new URL('./minilm-v1.onnx', location.href).href),
      ]);
      encodeText = embedText(new Tokenizer(config, {model_max_length: textTokens}), ort.Tensor, encoder);
    } else session = await ort.InferenceSession.create(new URL('./playground.onnx', location.href).href);
  }
  button.disabled = false;
  feedback.textContent = 'Ready';
  return {model, ort, session, prep, controls, encodeText, spatial, settings};
});
setup.catch(error => { feedback.textContent = error.message; });
form.addEventListener('submit', async event => {
  event.preventDefault();
  button.disabled = true;
  let bitmap;
  try {
    const {model, ort, session, prep, controls, encodeText, spatial, settings} = await setup;
    const sideLength = spatial ? ${detectorImageSize} : prep.size;
    let canvas;
    if (prep.kind === 'image' || spatial) {
      const input = captured ?? controls.get('image').files[0];
      bitmap = await createImageBitmap(input);
      canvas = document.createElement('canvas');
      canvas.width = canvas.height = sideLength;
      const ctx = canvas.getContext('2d');
      const side = Math.min(bitmap.width, bitmap.height);
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, sideLength, sideLength);
      if (spatial) ctx.drawImage(bitmap, 0, 0, sideLength, sideLength);
      else ctx.drawImage(bitmap, (bitmap.width-side)/2, (bitmap.height-side)/2, side, side, 0, 0, sideLength, sideLength);
      preview.src = canvas.toDataURL(); preview.hidden = false;
    }
    async function run() {
      if (encodeText) {
        const vector = await encodeText(controls.get('text').value);
        const prediction = tf.tidy(() => model.predict(tf.tensor2d(vector, [1, vector.length])));
        try { return Array.from(await prediction.data()); }
        finally { prediction.dispose(); }
      }
      if (prep.kind === 'audio') {
        const {decodeMono, logMel, bands, frames} = await import('./forge-spectrum.mjs');
        const pcm = await decodeMono(controls.get('clip').files[0]);
        const prediction = tf.tidy(() => model.predict(tf.tensor(logMel(pcm), [1, bands, frames, 1])));
        try { return Array.from(await prediction.data()); }
        finally { prediction.dispose(); }
      }
      if (session) {
        const rgb = tf.tidy(() => tf.browser.fromPixels(canvas).toFloat().div(255));
        try {
          const prediction = await session.run({ input: new ort.Tensor('float32', await rgb.data(), [1, sideLength, sideLength, 3]) });
          return Array.from(prediction.prediction.data);
        } finally { rgb.dispose(); }
      }
      const result = tf.tidy(() => {
      if (canvas) return model.predict(tf.browser.fromPixels(canvas).toFloat().div(255).expandDims(0));
      const vector = [];
      for (const feature of prep.features) {
        const raw = controls.get(feature.name).value;
        if (feature.kind === 'number') {
          const num = Number(raw);
          vector.push(raw && Number.isFinite(num) ? Math.max(-1e6, Math.min(1e6, (num - feature.mean) / feature.scale)) : 0);
        } else if (feature.encoding === 'ordinal') {
          vector.push(feature.values.indexOf(raw) + 1);
        } else {
          vector.push(...feature.values.map(value => Number(raw === value)), Number(!feature.values.includes(raw)));
        }
      }
      return model.predict(tf.tensor2d([vector]));
      });
      try { return Array.from(await result.data()); }
      finally { result.dispose(); }
    }
    const values = await run();
    if (spatial) {
      const view = document.createElement('canvas');
      const scale = Math.min(1, 1000 / Math.max(bitmap.width, bitmap.height));
      view.width = Math.max(1, Math.round(bitmap.width * scale));
      view.height = Math.max(1, Math.round(bitmap.height * scale));
      const ctx = view.getContext('2d');
      ctx.drawImage(bitmap, 0, 0, view.width, view.height);
      if (prep.kind === 'pose') {
        for (let i = 0; i < prep.labels.length; i++) {
          ctx.beginPath();
          ctx.arc(view.width * values[i * 2], view.height * values[i * 2 + 1], 5, 0, Math.PI * 2);
          ctx.fillStyle = settings.colors[i]; ctx.fill(); ctx.stroke();
        }
        feedback.textContent = prep.labels.length + ' predicted landmarks';
      } else if (prep.kind === 'detection') {
        const { decodeDetections } = await import('./forge-detections.mjs');
        const boxes = decodeDetections(values, prep.labels.length).filter(box => box.score >= 0.25);
        for (const box of boxes) {
          ctx.strokeStyle = settings.colors[box.label]; ctx.lineWidth = 2;
          ctx.strokeRect(box.x * view.width, box.y * view.height, box.width * view.width, box.height * view.height);
        }
        feedback.textContent = boxes.length + ' detected objects';
      } else {
        const grid = ${maskGrid}, classes = prep.labels.length + 1;
        const counts = new Array(classes).fill(0);
        ctx.globalAlpha = 0.55;
        for (let row = 0; row < grid; row++) for (let col = 0; col < grid; col++) {
          const start = (row * grid + col) * classes;
          let chosen = 0;
          for (let index = 1; index < classes; index++) if (values[start + index] > values[start + chosen]) chosen = index;
          counts[chosen]++;
          if (chosen) {
            ctx.fillStyle = settings.colors[chosen - 1];
            ctx.fillRect(col * view.width / grid, row * view.height / grid, view.width / grid + 0.5, view.height / grid + 0.5);
          }
        }
        feedback.textContent = ['Background', ...prep.labels].map((label, index) => label + ' ' + (100 * counts[index] / (grid * grid)).toFixed(1) + '%').join('\\n');
      }
      preview.src = view.toDataURL();
      return;
    }
    feedback.textContent = prep.target ? (values[0] * prep.target.scale + prep.target.mean).toFixed(3)
      : values.map((value, index) => ({value, name: prep.labels[index]})).sort((a,b) => b.value - a.value).slice(0,3)
        .map(({name,value}) => name + '  ' + (100*value).toFixed(1) + '%').join('\\n');
  } catch (error) { feedback.textContent = error.message; }
  finally { bitmap?.close(); button.disabled = false; }
});
`;
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; img-src 'self' data: blob:; style-src 'self'">
<title>Forge Playground</title><link rel="stylesheet" href="demo.css"><script src="demo.js" type="module"></script></head>
<body><main><h1>Forge Playground</h1><p></p><form><button disabled>Predict</button></form><img alt="Model input" hidden><output aria-live="polite">Loading model…</output></main></body></html>`;

export async function staticDemo(project: Project, files: Record<string, Uint8Array>, onnx?: Uint8Array<ArrayBuffer>) {
  async function runtime(url: string) {
    const response = await fetch(url);
    if (!response.ok) throw new Error('Could not prepare the local demo runtime.');
    return new Uint8Array(await response.arrayBuffer());
  }
  const tf = await runtime(tfjsUrl);
  const ort: Record<string, Uint8Array> = onnx || 'minilm-v1.onnx' in files ? {
    ...(onnx ? { 'playground.onnx': onnx } : {}),
    'ort-runtime.mjs': await runtime(ortUrl),
    'ort-wasm.mjs': await runtime(ortModuleUrl),
    'ort.wasm': await runtime(ortWasmUrl),
    'onnxruntime-LICENSE.txt': strToU8(ortLicense),
  } : {};
  return new Uint8Array(zipSync({
    ...files,
    ...ort,
    ...(onnx ? { 'forge-detections.mjs': strToU8(decode) } : {}),
    'index.html': strToU8(html),
    'demo.js': strToU8(js),
    'demo.css': strToU8(css + palette + 'video{max-width:100%;max-height:320px}'),
    'embed.mjs': strToU8(embed),
    'settings.json': strToU8(JSON.stringify({ name: project.name, description: project.description, colors: project.labels.map(label => label.color) })),
    'tf-runtime.js': tf,
    'README.md': strToU8(`# Forge playground\n\nServe this folder from a static host or start \`python -m http.server\` and open its local URL. The demo runs locally and contains no training examples. To embed it on a page, point the script and custom element to your hosted export. Add \`input="webcam"\` to offer camera access in supported browsers.\n\n\`\`\`html\n<script type="module" src="/demo/embed.mjs"></script>\n<forja-playground src="/demo/index.html" theme="auto"></forja-playground>\n\`\`\`\n\nProject: ${safeFilename(project.name)}\n`),
  }, { level: 0 }));
}
