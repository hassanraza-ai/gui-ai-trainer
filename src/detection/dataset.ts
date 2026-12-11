import { strFromU8, strToU8, unzipSync, zipSync } from 'fflate';
import { z } from 'zod';
import { parse as parseYaml } from 'yaml';
import { importImages, splitOptions } from '../data/dataset';
import { getAsset } from '../data/db';
import { safeFilename } from '../data/download';
import { makeLabel, uid, type Project, type Sample, type Split } from '../domain';
import { boundedBox, withBoxes, type Bounds } from './boxes';

export type DetectionFormat = 'coco' | 'yolo' | 'voc';
type LabeledBox = Bounds & { label: string };
type ImageEntry = { path: string; split: Split; width?: number; height?: number; boxes: LabeledBox[] };

const formats = /\.(?:png|jpe?g|webp|bmp|gif)$/i;
const maxBytes = 180 * 1024 ** 2;
const maximumImages = 5000;
const fileName = (path: string) => path.split('/').at(-1)!;
const baseName = (path: string) => fileName(path).replace(/\.[^.]+$/, '');
const folderName = (path: string) => path.split('/').slice(0, -1).join('/');
const splitFrom = (path: string) => path.toLowerCase().split(/[\/_.-]/).reduce<Split>((result, term) =>
  term === 'test' || /^test\d+$/.test(term) ? 'test' : ['val', 'valid', 'validation'].includes(term) || /^val\d+$/.test(term) ? 'val' : result, 'train');
const encode = (value: unknown) => strToU8(JSON.stringify(value, null, 2));
const xmlText = (value: string) => value.replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' }[char]!));

function dimension(value: number) {
  return Number.isInteger(value) && value > 0 && value <= 36_000_000;
}

function annotation(label: string, left: number, top: number, width: number, height: number): LabeledBox {
  if (!label.trim() || label.length > 180 || ![left, top, width, height].every(Number.isFinite) || width <= 0 || height <= 0) {
    throw new Error('The dataset contains an invalid class name or bounding box.');
  }
  const box = boundedBox({ x: left, y: top }, { x: left + width, y: top + height });
  if (box.width <= 0 || box.height <= 0) throw new Error('A bounding box lies outside its image.');
  return { label: label.trim(), ...box };
}

const number = z.number().finite();
const cocoSchema = z.object({
  images: z.array(z.object({ id: z.number().int(), file_name: z.string().min(1), width: number, height: number })).max(maximumImages),
  categories: z.array(z.object({ id: z.number().int(), name: z.string().min(1).max(180) })).max(128),
  annotations: z.array(z.object({
    image_id: z.number().int(), category_id: z.number().int(), bbox: z.tuple([number, number, number, number]), iscrowd: z.number().optional(),
  })).max(200_000),
});

function readCoco(files: Record<string, Uint8Array>, names: string[]): ImageEntry[] {
  const manifests = names.filter(name => /\.json$/i.test(name) && !/(^|\/)forge-splits\.json$/.test(name));
  if (!manifests.length) throw new Error('Include a COCO annotations JSON file in the archive.');
  const parsed: ImageEntry[] = [];
  for (const name of manifests) {
    const raw = JSON.parse(strFromU8(files[name]));
    if (!raw?.images || !raw?.categories || !raw?.annotations) continue;
    const coco = cocoSchema.parse(raw);
    const classes = new Map(coco.categories.map(category => [category.id, category.name]));
    const images = new Map(coco.images.map(image => {
      if (!dimension(image.width) || !dimension(image.height)) throw new Error('A COCO image has invalid dimensions.');
      const split = splitFrom(name + '/' + folderName(image.file_name));
      return [image.id, { path: image.file_name, width: image.width, height: image.height, split, boxes: [] as LabeledBox[] }];
    }));
    if (images.size !== coco.images.length || classes.size !== coco.categories.length) throw new Error('COCO image and category IDs must be unique.');
    for (const item of coco.annotations) {
      if (item.iscrowd) continue;
      const image = images.get(item.image_id);
      const label = classes.get(item.category_id);
      if (!image || !label) throw new Error('A COCO annotation references an unknown image or class.');
      const [x, y, w, h] = item.bbox;
      image.boxes.push(annotation(label, x / image.width, y / image.height, w / image.width, h / image.height));
    }
    parsed.push(...images.values());
  }
  if (!parsed.length) throw new Error('No COCO images were found in the annotations.');
  return parsed;
}

function readYolo(files: Record<string, Uint8Array>, names: string[]): ImageEntry[] {
  const metadata = names.find(name => /(^|\/)(data|dataset)\.ya?ml$/i.test(name));
  const fallback = names.find(name => /(^|\/)classes\.txt$/i.test(name));
  const lookup = metadata ? parseYaml(strFromU8(files[metadata]), { maxAliasCount: 0 })?.names : fallback ? strFromU8(files[fallback]).trim().split(/\r?\n/) : undefined;
  if (!lookup || typeof lookup !== 'object') throw new Error('Include data.yaml with class names or a classes.txt file.');
  const imagePaths = names.filter(name => formats.test(name));
  return imagePaths.map(path => {
    const relative = path.replace(/\.[^.]+$/, '.txt');
    const alternative = relative.replace(/(^|\/)images\//i, '$1labels/').replace(/\/images\/([^/]+)$/i, '/labels/$1');
    const labelSource = files[alternative] ?? files[relative];
    const boxes = labelSource ? strFromU8(labelSource).split(/\r?\n/).filter(line => line.trim()).map(line => {
      const fields = line.trim().split(/\s+/);
      const [labelId, centerX, centerY, width, height] = fields.map(Number);
      const label = Object.hasOwn(lookup, labelId) && lookup[labelId];
      if (fields.length !== 5 || !Number.isInteger(labelId) || typeof label !== 'string' ||
        ![centerX, centerY, width, height].every(value => value >= 0 && value <= 1)) {
        throw new Error(`Invalid YOLO box for “${fileName(path)}”.`);
      }
      return annotation(label, centerX - width / 2, centerY - height / 2, width, height);
    }) : [];
    return { path, boxes, split: splitFrom(folderName(path)) };
  });
}

function readVoc(files: Record<string, Uint8Array>, names: string[]): ImageEntry[] {
  const splitPaths = new Map<string, Split>();
  for (const name of names) {
    if (!/(^|\/)ImageSets\/Main\/(train|val|test)\.txt$/i.test(name)) continue;
    const split = baseName(name).toLowerCase() as Split;
    for (const id of strFromU8(files[name]).trim().split(/\s+/)) if (id) splitPaths.set(id, split);
  }
  return names.filter(name => /\.xml$/i.test(name)).map(name => {
    const source = strFromU8(files[name]);
    if (/<!DOCTYPE/i.test(source)) throw new Error('VOC annotation XML must omit document type declarations.');
    const doc = new DOMParser().parseFromString(source, 'application/xml');
    if (doc.documentElement.localName !== 'annotation') throw new Error(`Invalid VOC XML “${fileName(name)}”.`);
    const value = (node: ParentNode, selector: string) => node.querySelector(selector)?.textContent?.trim() ?? '';
    const path = value(doc, 'annotation > filename');
    const width = Number(value(doc, 'size > width'));
    const height = Number(value(doc, 'size > height'));
    if (!path || !dimension(width) || !dimension(height)) throw new Error('A VOC annotation needs a filename and image dimensions.');
    const boxValue = (node: Element, side: string) => {
      const raw = value(node, 'bndbox > ' + side);
      return raw ? Number(raw) : NaN;
    };
    const boxes = [...doc.querySelectorAll('annotation > object')].map(node => {
      const left = boxValue(node, 'xmin') - 1;
      const top = boxValue(node, 'ymin') - 1;
      return annotation(value(node, 'name'), left / width, top / height, (boxValue(node, 'xmax') - left) / width, (boxValue(node, 'ymax') - top) / height);
    });
    return { path, width, height, boxes, split: splitPaths.get(baseName(path)) ?? splitFrom(folderName(name) + '/' + folderName(path)) };
  });
}

export async function importDetection(project: Project, file: File, format: DetectionFormat, progress?: (completed: number) => void) {
  if (file.size > maxBytes) throw new Error('Choose an annotation archive under 180 MB.');
  let bytes = 0;
  let count = 0;
  const files = unzipSync(new Uint8Array(await file.arrayBuffer()), { filter: entry => {
    if (entry.name.startsWith('/') || entry.name.includes('\\') || entry.name.split('/').includes('..') || entry.name.split('/').some(part => part.startsWith('.'))) return false;
    if (!/\.(?:png|jpe?g|webp|bmp|gif|json|ya?ml|txt|xml)$/i.test(entry.name)) return false;
    bytes += entry.originalSize;
    if (++count > 20_000 || bytes > maxBytes) throw new Error('The annotation archive exceeds its extraction budget.');
    return true;
  } });
  const names = Object.keys(files);
  const entries = format === 'coco' ? readCoco(files, names) : format === 'yolo' ? readYolo(files, names) : readVoc(files, names);
  if (!entries.length || entries.length + project.samples.length > maximumImages) throw new Error('Import up to 5,000 images in a detection project.');
  const imagePaths = names.filter(name => formats.test(name));
  const byName = new Map<string, string[]>();
  for (const path of imagePaths) {
    const name = fileName(path);
    const items = byName.get(name) ?? [];
    items.push(path);
    byName.set(name, items);
  }
  const labels = [...project.labels];
  const images = entries.map(item => {
    const matched = byName.get(fileName(item.path));
    const path = files[item.path] ? item.path : matched?.find(name => name.endsWith('/' + item.path)) ?? (matched?.length === 1 ? matched[0] : undefined);
    if (!path || !formats.test(path) || !files[path]) throw new Error(`Could not match an image to “${item.path}”.`);
    if (item.boxes.length > 300) throw new Error(`“${item.path}” has more than 300 boxes.`);
    const boxes = item.boxes.map(({ label, ...bounds }) => {
      let entry = labels.find(value => value.name.toLowerCase() === label.toLowerCase());
      if (!entry) {
        if (labels.length >= 128) throw new Error('A detection dataset can contain up to 128 classes.');
        labels.push(entry = makeLabel(label, labels.length));
      }
      return { id: uid(), labelId: entry.id, ...bounds };
    });
    return { ...item, path, boxes };
  });
  const seen = new Set(project.samples.map(item => item.hash));
  const items: Sample[] = [];
  const errors: string[] = [];
  let duplicates = 0;
  for (const [index, image] of images.entries()) {
    const input = { name: fileName(image.path), labels: [], blob: new Blob([new Uint8Array(files[image.path])]) };
    const imported = await importImages({ ...project, samples: [], labels }, [input], '');
    const sample = imported.items[0];
    if (!sample) errors.push(...imported.errors);
    else if (image.width && (sample.width !== image.width || sample.height !== image.height)) errors.push(`${input.name} dimensions differ from the annotations.`);
    else if (seen.has(sample.hash)) duplicates++;
    else {
      const split = project.splitLocked && image.split === 'test' ? 'train' : image.split;
      seen.add(sample.hash);
      items.push(withBoxes({ ...sample, split, group: file.name.slice(0, 1000) }, image.boxes));
    }
    progress?.(index + 1);
  }
  return { items, labels, duplicates, errors };
}

export async function exportDetection(project: Project, format: DetectionFormat) {
  const labels = project.labels;
  const classes = new Map(labels.map((label, index) => [label.id, index]));
  const entries: Record<string, Uint8Array> = Object.create(null);
  const use = project.samples.filter(sample => !sample.excluded && sample.boxes && sample.width && sample.height);
  if (!use.length) throw new Error('Annotate an image or mark it as background before exporting.');
  const images: Array<{ id: number; path: string; name: string; sample: Sample }> = [];
  let size = 0;
  for (const [index, sample] of use.entries()) {
    const blob = await getAsset(sample.hash);
    size += blob.size + (sample.boxes?.length ?? 0) * 400;
    if (size > maxBytes) throw new Error('This dataset exceeds the 180 MB archive budget.');
    const ext = { 'image/jpeg': 'jpg', 'image/png': 'png', 'image/webp': 'webp', 'image/bmp': 'bmp', 'image/gif': 'gif' }[sample.mime];
    if (!ext) throw new Error('An image is stored in an unsupported format.');
    const name = `${index + 1}-${safeFilename(baseName(sample.name))}.${ext}`;
    const path = format === 'voc' ? `JPEGImages/${name}` : `images/${sample.split}/${name}`;
    entries[path] = new Uint8Array(await blob.arrayBuffer());
    images.push({ id: index + 1, path, name, sample });
  }

  if (format === 'coco') {
    const categories = labels.map((label, index) => ({ id: index + 1, name: label.name }));
    let id = 0;
    for (const split of splitOptions) {
      const selected = images.filter(image => image.sample.split === split);
      if (!selected.length) continue;
      entries[`annotations/instances_${split}.json`] = encode({ categories,
        images: selected.map(({ id, path, sample }) => ({ id, file_name: path, width: sample.width, height: sample.height })),
        annotations: selected.flatMap(image => image.sample.boxes!.map(box => {
          const bbox = [box.x * image.sample.width!, box.y * image.sample.height!, box.width * image.sample.width!, box.height * image.sample.height!];
          return { id: ++id, image_id: image.id, category_id: classes.get(box.labelId)! + 1, bbox, area: bbox[2] * bbox[3], iscrowd: 0 };
        })),
      });
    }
  } else if (format === 'yolo') {
    entries['data.yaml'] = strToU8(['path: .', 'train: images/train', 'val: images/val', ...(images.some(item => item.sample.split === 'test') ? ['test: images/test'] : []),
      'names: ' + JSON.stringify(labels.map(item => item.name)), ''].join('\n'));
    for (const { name, sample } of images) {
      entries[`labels/${sample.split}/${baseName(name)}.txt`] = strToU8(sample.boxes!.map(box =>
        [classes.get(box.labelId), box.x + box.width / 2, box.y + box.height / 2, box.width, box.height].join(' ')).join('\n'));
    }
  } else {
    for (const split of splitOptions) {
      entries[`ImageSets/Main/${split}.txt`] = strToU8(images.filter(item => item.sample.split === split).map(item => baseName(item.name)).join('\n'));
    }
    for (const { name, sample } of images) {
      const width = sample.width!;
      const height = sample.height!;
      const objects = sample.boxes!.map(box => `<object><name>${xmlText(labels[classes.get(box.labelId)!].name)}</name><pose>Unspecified</pose><truncated>0</truncated><difficult>0</difficult><bndbox><xmin>${Math.floor(box.x * width) + 1}</xmin><ymin>${Math.floor(box.y * height) + 1}</ymin><xmax>${Math.min(width, Math.ceil((box.x + box.width) * width))}</xmax><ymax>${Math.min(height, Math.ceil((box.y + box.height) * height))}</ymax></bndbox></object>`);
      entries[`Annotations/${baseName(name)}.xml`] = strToU8(`<?xml version="1.0" encoding="UTF-8"?>\n<annotation><filename>${xmlText(name)}</filename><size><width>${width}</width><height>${height}</height><depth>3</depth></size>${objects.join('')}</annotation>\n`);
    }
  }
  return new Uint8Array(zipSync(entries, { level: 0 }));
}
