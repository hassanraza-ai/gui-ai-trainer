import { strToU8, zipSync } from 'fflate';
import tfjsUrl from '@tensorflow/tfjs/dist/tf.fesm.min.js?url';
import { safeFilename } from '../data/download';
import type { Project } from '../domain';

const css = `body{color:#f5efe4;background:#151412;font:16px system-ui,sans-serif;margin:0;padding:22px}main{max-width:680px;margin:40px auto;background:#201e1a;border:1px solid #54483a;border-radius:12px;padding:22px}h1{margin:0;color:#ffbc72}form{display:grid;gap:12px;margin-top:18px}label{display:grid;gap:4px}input,select,button{font:inherit;padding:8px;border-radius:6px;border:1px solid #685848;background:#28251f;color:inherit}button{width:max-content;background:#ffbc72;color:#22160c;cursor:pointer}output{display:block;white-space:pre-wrap;margin-top:15px}img{display:block;max-width:100%;max-height:320px;margin-top:12px}`;
const js = `/* Forge static playground */
import * as tf from './tf-runtime.js';
const form = document.querySelector('form');
const feedback = document.querySelector('output');
const preview = document.querySelector('img');
const button = document.querySelector('button');
const setup = Promise.all(['settings.json','preprocess.json'].map(async path => {
  const response = await fetch(path);
  if (!response.ok) throw new Error('Could not load demo settings.');
  return response.json();
})).then(async ([settings, prep]) => {
  document.title = settings.name;
  document.querySelector('h1').textContent = settings.name;
  document.querySelector('p').textContent = settings.description || 'Choose an input and run the model.';
  const controls = new Map();
  function field(name, node) {
    const label = document.createElement('label');
    label.append(name, node);
    form.insertBefore(label, button);
    return node;
  }
  if (prep.kind === 'image') {
    const input = document.createElement('input');
    input.type = 'file'; input.accept = 'image/*'; input.required = true;
    controls.set('image', field('Input image', input));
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
  const model = await tf.loadLayersModel(new URL('model.json', location.href).href);
  button.disabled = false;
  feedback.textContent = 'Ready';
  return {model, prep, controls};
});
setup.catch(error => { feedback.textContent = error.message; });
form.addEventListener('submit', async event => {
  event.preventDefault();
  button.disabled = true;
  let bitmap;
  try {
    const {model, prep, controls} = await setup;
    let canvas;
    if (prep.kind === 'image') {
      const input = controls.get('image').files[0];
      bitmap = await createImageBitmap(input);
      canvas = document.createElement('canvas');
      canvas.width = canvas.height = prep.size;
      const ctx = canvas.getContext('2d');
      const side = Math.min(bitmap.width, bitmap.height);
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, prep.size, prep.size);
      ctx.drawImage(bitmap, (bitmap.width-side)/2, (bitmap.height-side)/2, side, side, 0, 0, prep.size, prep.size);
      preview.src = canvas.toDataURL(); preview.hidden = false;
    }
    const result = tf.tidy(() => {
      if (canvas) return model.predict(tf.browser.fromPixels(canvas).toFloat().div(255).expandDims(0));
      const vector = [];
      for (const feature of prep.features) {
        const raw = controls.get(feature.name).value;
        if (feature.kind === 'number') {
          const num = Number(raw);
          vector.push(raw && Number.isFinite(num) ? Math.max(-1e6, Math.min(1e6, (num - feature.mean) / feature.scale)) : 0);
        } else {
          vector.push(...feature.values.map(value => Number(raw === value)), Number(!feature.values.includes(raw)));
        }
      }
      return model.predict(tf.tensor2d([vector]));
    });
    try {
      const values = Array.from(await result.data());
      feedback.textContent = prep.target ? (values[0] * prep.target.scale + prep.target.mean).toFixed(3)
        : values.map((value, index) => ({value, name: prep.labels[index]})).sort((a,b) => b.value - a.value).slice(0,3)
          .map(({name,value}) => name + '  ' + (100*value).toFixed(1) + '%').join('\\n');
    } finally { result.dispose(); }
  } catch (error) { feedback.textContent = error.message; }
  finally { bitmap?.close(); button.disabled = false; }
});
`;
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; img-src 'self' data: blob:; style-src 'self'">
<title>Forge Playground</title><link rel="stylesheet" href="demo.css"><script src="demo.js" type="module"></script></head>
<body><main><h1>Forge Playground</h1><p></p><form><button disabled>Predict</button></form><img alt="Model input" hidden><output aria-live="polite">Loading model…</output></main></body></html>`;

export async function staticDemo(project: Project, files: Record<string, Uint8Array>) {
  const response = await fetch(tfjsUrl);
  if (!response.ok) throw new Error('Could not prepare the local demo runtime.');
  return new Uint8Array(zipSync({
    ...files,
    'index.html': strToU8(html),
    'demo.js': strToU8(js),
    'demo.css': strToU8(css),
    'settings.json': strToU8(JSON.stringify({ name: project.name, description: project.description })),
    'tf-runtime.js': new Uint8Array(await response.arrayBuffer()),
    'README.md': strToU8(`# Forge playground\n\nServe this folder from a static host or start \`python -m http.server\` and open its local URL. To embed it, use an iframe pointing to the hosted index.html. The demo runs locally and contains no training examples.\n\nProject: ${safeFilename(project.name)}\n`),
  }, { level: 0 }));
}
