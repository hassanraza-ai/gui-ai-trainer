import { backboneIds, createProject, makeModel, type Layer, type ModelSpec, type Project, type Task, uid } from '../domain';
import { sampleClips } from '../audio/clips';
import { backboneNames, backbones } from '../ml/backbones';
import { zlibSync } from 'fflate';
import { importImages, seeded, splitDataset, storeTable, type InputImage } from './dataset';
import { storeText } from '../text/examples';

export const templates = [
  { id: 'shapes', name: 'Shape sorter', task: 'image-classification', description: 'Teach a camera to tell circles from squares and triangles.', color: 'orange' },
  { id: 'textures', name: 'Surface inspector', task: 'image-classification', description: 'Sort woven, striped and speckled surfaces.', color: 'green' },
  { id: 'badges', name: 'Badge tagger', task: 'image-multilabel', description: 'Apply several tags to a single image.', color: 'purple' },
  { id: 'tones', name: 'Sound classifier', task: 'audio-classification', description: 'Classify two kinds of beep and background audio.', color: 'blue' },
  { id: 'topics', name: 'Topic classifier', task: 'text-classification', description: 'Classify short messages with frozen MiniLM embeddings.', color: 'green' },
  { id: 'flowers', name: 'Flower classifier', task: 'tabular-classification', description: 'Identify a flower from measurements in a CSV.', color: 'blue' },
  { id: 'energy', name: 'Energy estimator', task: 'tabular-regression', description: 'Predict a number from a mix of numeric and categorical features.', color: 'gold' },
] as const satisfies ReadonlyArray<{ id: string; name: string; task: Task; description: string; color: string }>;
export type Template = typeof templates[number];

type ConvProfile = 'tiny' | 'balanced' | 'depthwise' | 'dense' | typeof backboneIds[number];
type DenseProfile = 'compact' | 'wide' | 'regularized';
export const imageModels: ReadonlyArray<{ id: ConvProfile; name: string; description: string }> = [
  { id: 'tiny', name: 'Tiny CNN', description: 'A quick start for small images' },
  { id: 'balanced', name: 'Balanced CNN', description: 'Three convolution blocks and normalization' },
  { id: 'depthwise', name: 'Depthwise CNN', description: 'Mobile-style separable convolutions' },
  { id: 'dense', name: 'Pixel MLP', description: 'A fully connected image baseline' },
  ...backboneIds.map(id => ({ id, name: backboneNames[id], description: 'Frozen ImageNet feature extractor with a trainable head' })),
];
export const tableModels: ReadonlyArray<{ id: DenseProfile; name: string; description: string }> = [
  { id: 'compact', name: 'Tabular MLP', description: 'A small general-purpose baseline' },
  { id: 'wide', name: 'Wide MLP', description: 'Larger feature interactions' },
  { id: 'regularized', name: 'Regularized MLP', description: 'Dropout for smaller datasets' },
];

export function makePresetModel(task: Task, profile: string): ModelSpec {
  const base = makeModel(task);
  const conv = (filters: number, stride = 1): Layer => ({ id: uid(), type: 'conv', filters, kernel: 3, stride, activation: 'relu' });
  const pool = (): Layer => ({ id: uid(), type: 'maxpool', size: 2 });
  const dense = (units: number): Layer => ({ id: uid(), type: 'dense', units, activation: 'relu' });
  const drop = (rate: number): Layer => ({ id: uid(), type: 'dropout', rate });
  const backbone = backboneIds.find(id => id === profile);
  if (backbone && task.startsWith('image-')) {
    return { name: backboneNames[backbone], backbone, imageSize: backbones[backbone].size, layers: [dense(96), drop(0.15)] };
  }
  if (profile === 'balanced') return { name: 'Balanced CNN', imageSize: 48, layers: [conv(12), pool(), conv(24), { id: uid(), type: 'batchnorm' }, pool(), conv(32), { id: uid(), type: 'gap' }, dense(32), drop(0.15)] };
  if (profile === 'depthwise') return { name: 'Depthwise CNN', imageSize: 48, layers: [conv(16, 2), { id: uid(), type: 'depthwise', filters: 1, kernel: 3, stride: 2, activation: 'relu' }, conv(24), { id: uid(), type: 'depthwise', filters: 1, kernel: 3, stride: 2, activation: 'relu' }, { id: uid(), type: 'gap' }, dense(24)] };
  if (profile === 'dense') return { name: 'Pixel MLP', imageSize: 24, layers: [{ id: uid(), type: 'flatten' }, dense(48), drop(0.1), dense(24)] };
  if (profile === 'wide') return { ...base, name: 'Wide MLP', layers: [dense(64), dense(32), dense(16)] };
  if (profile === 'regularized') return { ...base, name: 'Regularized MLP', layers: [dense(48), drop(0.2), dense(24), drop(0.1)] };
  return base;
}

function drawShape(ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D, shape: number, radius: number) {
  ctx.beginPath();
  if (shape === 0) ctx.arc(0, 0, radius, 0, 2 * Math.PI);
  if (shape === 1) ctx.rect(-radius * 0.84, -radius * 0.84, radius * 1.68, radius * 1.68);
  if (shape === 2) {
    ctx.moveTo(0, -radius);
    ctx.lineTo(radius, radius * 0.76);
    ctx.lineTo(-radius, radius * 0.76);
    ctx.closePath();
  }
}

function pngChunk(type: string, data: Uint8Array) {
  const block = new Uint8Array(data.length + 12);
  const view = new DataView(block.buffer);
  view.setUint32(0, data.length);
  block.set(new TextEncoder().encode(type), 4);
  block.set(data, 8);
  let checksum = 0xffffffff;
  for (const byte of block.subarray(4, -4)) {
    checksum ^= byte;
    for (let bit = 0; bit < 8; bit++) checksum = (checksum >>> 1) ^ ((checksum & 1) ? 0xedb88320 : 0);
  }
  view.setUint32(block.length - 4, (checksum ^ 0xffffffff) >>> 0);
  return block;
}

function encodeSample(pixels: ImageData) {
  const { width, height, data } = pixels;
  const header = new Uint8Array(13);
  const view = new DataView(header.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  header.set([8, 6], 8);
  const stride = width * 4;
  const unfiltered = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y++) unfiltered.set(data.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  return new Blob([
    new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), pngChunk('IHDR', header),
    pngChunk('IDAT', zlibSync(unfiltered, { level: 2 })), pngChunk('IEND', new Uint8Array()),
  ], { type: 'image/png' });
}

function makeImageData(id: Template['id']): InputImage[] {
  const random = seeded(229);
  const images: InputImage[] = [];
  const canvas = typeof OffscreenCanvas === 'undefined' ? document.createElement('canvas') : new OffscreenCanvas(80, 80);
  canvas.width = 80;
  canvas.height = 80;
  const ctx = canvas.getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
  if (!ctx) throw new Error('Could not prepare the sample images.');
  const names = id === 'textures' ? ['Woven', 'Striped', 'Speckled'] : ['Circle', 'Square', 'Triangle'];
  for (let index = 0; index < 72; index++) {
    const type = index % 3;
    const warm = index % 2 === 0;
    const texture = Math.floor(random() * 6);
    ctx.resetTransform();
    ctx.fillStyle = `hsl(${206 + texture * 12}, 18%, ${10 + texture}%)`;
    ctx.fillRect(0, 0, 80, 80);
    ctx.fillStyle = `hsl(${warm ? 28 + texture * 4 : 150 + texture * 8}, 70%, ${58 + texture * 2}%)`;
    ctx.strokeStyle = ctx.fillStyle;
    if (id === 'textures') {
      for (let line = 0; line < 10; line++) {
        const shift = Math.floor(random() * 4);
        if (type !== 2) ctx.fillRect(line * 8 + shift, 0, 1 + texture, 80);
        if (type === 0) ctx.fillRect(0, line * 8 + shift, 80, 2 + shift);
      }
      if (type === 2) {
        for (let spot = 0; spot < 37; spot++) {
          ctx.beginPath();
          ctx.arc(Math.floor(random() * 80), Math.floor(random() * 80), 1 + random() * 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    } else {
      ctx.translate(36 + random() * 8, 36 + random() * 8);
      ctx.rotate((random() - 0.5) * 0.65);
      drawShape(ctx, type, 19 + random() * 11);
      if (id === 'badges' && index % 4 < 2) {
        ctx.lineWidth = 5;
        ctx.stroke();
      } else ctx.fill();
    }
    const labels = id === 'badges' ? [names[type], warm ? 'Warm' : 'Cool', index % 4 < 2 ? 'Outlined' : 'Solid'] : [names[type]];
    images.push({ name: `${names[type].toLowerCase()}-${String(index + 1).padStart(2, '0')}.png`, labels, blob: encodeSample(ctx.getImageData(0, 0, 80, 80)) });
  }
  return images;
}

export async function templateDataset(project: Project, id: Template['id']) {
  if (id === 'topics') {
    const examples = {
      Gardening: ['Water the seedlings before sunrise', 'The roses are covered in aphids', 'Fill the planter with compost', 'Prune the apple tree in winter', 'My tomatoes are finally ripe', 'Plant tulip bulbs before the first frost', 'The basil needs a larger pot', 'Spread mulch to keep the soil moist', 'Thin the carrot seedlings to leave room', 'Pick the cucumbers before they turn yellow'],
      Travel: ['The flight to Lisbon leaves at noon', 'Can we check into the hotel early?', 'I booked a train to the airport', 'The airline lost my suitcase', 'Do I need a visa for this trip?', 'Our tour bus stops at the museum', 'Please send me the itinerary', 'We missed the ferry to the island', 'My passport expires in October', 'Rent a car after we land'],
      Cooking: ['Whisk the eggs with melted butter', 'Bake the bread for half an hour', 'Taste the sauce before adding salt', 'Chop the onion into small pieces', 'Simmer the soup over low heat', 'The recipe calls for a cup of flour', 'Add olive oil to the hot pan', 'Knead the dough until it feels smooth', 'Toast the spices before grinding them', 'Let the cake cool on a wire rack'],
    };
    const stored = await storeText(project, Object.entries(examples).flatMap(([label, texts]) => texts.map(text => ({ text, label, group: 'Forge sample data' }))));
    if (!stored.items.length) throw new Error(stored.errors[0] ?? 'Sample text is already in this project.');
    const next = { ...project, labels: stored.labels, samples: [...project.samples, ...stored.items] };
    return { ...next, samples: splitDataset(next, 0.7, 0.15) };
  }
  if (id === 'tones') {
    const data = await sampleClips(project);
    if (!data.items.length) throw new Error(data.errors[0] ?? 'Sample clips are already in this project.');
    const next = { ...project, labels: data.labels, samples: [...project.samples, ...data.items] };
    return { ...next, samples: splitDataset(next, 0.7, 0.15) };
  }
  if (id === 'flowers' || id === 'energy') {
    const random = seeded(916);
    const columns = id === 'flowers'
      ? [{ name: 'petal_length', kind: 'number' }, { name: 'petal_width', kind: 'number' }, { name: 'stem_length', kind: 'number' }, { name: 'variety', kind: 'category' }] as const
      : [{ name: 'area_m2', kind: 'number' }, { name: 'outdoor_c', kind: 'number' }, { name: 'insulation', kind: 'category' }, { name: 'energy_kwh', kind: 'number' }] as const;
    const rows = Array.from({ length: 84 }, (_, index) => {
      const group = index % 3;
      if (id === 'flowers') return [
        (1.2 + group * 2 + random() * 0.9).toFixed(2), (0.4 + group * 0.7 + random() * 0.4).toFixed(2),
        (12 + group * 6 + random() * 7).toFixed(1), ['Alpine', 'Meadow', 'Coastal'][group],
      ];
      const area = 45 + Math.floor(random() * 125);
      const outdoor = -4 + Math.floor(random() * 23);
      return [String(area), String(outdoor), ['Poor', 'Standard', 'High'][group], (area * 0.19 + (19 - outdoor) * 0.85 + (2 - group) * 8 + random() * 2).toFixed(2)];
    });
    const target = columns[3].name;
    const data = await storeTable(project, [...columns], rows, target, 'Forge sample data');
    const updated = { ...project, target, columns: [...columns], labels: data.labels, samples: [...project.samples, ...data.samples] };
    return { ...updated, samples: splitDataset(updated, 0.7, 0.15) };
  }
  const data = await importImages(project, makeImageData(id), '');
  if (!data.items.length && !data.duplicates) throw new Error(data.errors[0] ?? 'Could not generate sample data.');
  const updated = { ...project, labels: data.labels, samples: [...project.samples, ...data.items] };
  return { ...updated, samples: splitDataset(updated, 0.7, 0.15) };
}

export async function projectFromTemplate(template: Template) {
  const project = createProject(template.name, template.task, template.description);
  const updated = await templateDataset(project, template.id);
  return { ...updated, guided: true, config: { ...updated.config, epochs: template.id === 'energy' ? 24 : 12 } };
}
