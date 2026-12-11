import type { Label, MaskRegion, Point } from '../domain';

export const maskGrid = 28;
export const maskFeatures = 64;
export const maskPixels = maskGrid ** 2;

function contains(point: Point, polygon: Point[]) {
  let inside = false;
  for (let current = 0, previous = polygon.length - 1; current < polygon.length; previous = current++) {
    const a = polygon[current];
    const b = polygon[previous];
    if ((a.y > point.y) !== (b.y > point.y) && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}

export function rasterize(regions: MaskRegion[], labels: Label[]) {
  const ids = new Map(labels.map((label, index) => [label.id, index + 1]));
  const mask = Array<number>(maskPixels).fill(0);
  for (const region of regions) {
    const id = ids.get(region.labelId);
    if (id === undefined) continue;
    for (let pixel = 0; pixel < mask.length; pixel++) {
      const center = { x: (pixel % maskGrid + 0.5) / maskGrid, y: (Math.floor(pixel / maskGrid) + 0.5) / maskGrid };
      if (contains(center, region.points)) mask[pixel] = id;
    }
  }
  return mask;
}

export function maskTargets(mask: number[], classes: number) {
  const row = new Array<number>(maskPixels * classes).fill(0);
  for (const [index, label] of mask.entries()) row[index * classes + label] = 1;
  return row;
}

export function sparseMask(scores: ArrayLike<number>, count: number) {
  return Array.from({ length: maskPixels }, (_, index) => {
    const offset = index * count;
    let top = 0;
    for (let label = 1; label < count; label++) if (scores[offset + label] > scores[offset + top]) top = label;
    return top;
  });
}

export function maskMetrics(examples: { mask?: number[]; actualMask?: number[] }[], classes: number) {
  const actual = new Uint32Array(classes + 1);
  const guessed = new Uint32Array(classes + 1);
  const intersection = new Uint32Array(classes + 1);
  let pixels = 0;
  for (const example of examples) {
    if (!example.mask || !example.actualMask || example.mask.length !== example.actualMask.length) continue;
    for (const [index, id] of example.actualMask.entries()) {
      const predicted = example.mask[index];
      actual[id]++;
      guessed[predicted]++;
      if (id === predicted) intersection[id]++;
      pixels++;
    }
  }
  const perClass = Array.from(actual, (count, label) => {
    const matched = intersection[label];
    const union = count + guessed[label] - matched;
    return { label, count, iou: union ? matched / union : null, dice: union ? 2 * matched / (count + guessed[label]) : null };
  });
  const foreground = perClass.slice(1).filter(item => item.iou !== null);
  return {
    perClass, accuracy: pixels ? intersection.reduce((sum, count) => sum + count, 0) / pixels : null,
    meanIou: foreground.length ? foreground.reduce((sum, item) => sum + item.iou!, 0) / foreground.length : null,
    meanDice: foreground.length ? foreground.reduce((sum, item) => sum + item.dice!, 0) / foreground.length : null,
  };
}
