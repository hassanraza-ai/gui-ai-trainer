import type { BoxAnnotation, Label } from '../domain';
import { boundedBox } from './boxes';
import { suppressBoxes, type DetectedBox, type DetectionTarget } from './metrics';

export const detectorImageSize = 224;
export const detectorGrid = 7;
export const detectorFeatures = 576;
export const detectorAnchors = 3;
export const detectionShape = [detectorGrid, detectorGrid, detectorFeatures];

export const detectionFields = (classes: number) => 5 + classes;
export const detectionChannels = (classes: number) => detectorAnchors * detectionFields(classes);
export const detectionOutputSize = (classes: number) => detectorGrid ** 2 * detectionChannels(classes);

export function detectionTargets(boxes: BoxAnnotation[], labels: Label[]): DetectionTarget[] {
  const classIndex = new Map(labels.map((label, index) => [label.id, index]));
  return boxes.flatMap(({ labelId, x, y, width, height }) => {
    const label = classIndex.get(labelId);
    return label === undefined ? [] : [{ x, y, width, height, label }];
  });
}

export function encodeDetections(boxes: DetectionTarget[], classes: number) {
  const fields = detectionFields(classes);
  const values = new Array<number>(detectionOutputSize(classes)).fill(0);
  const occupied = new Uint8Array(detectorGrid ** 2);
  // Assign the largest boxes first so the same anchors see the same ordering each epoch.
  for (const box of boxes.toSorted((left, right) => right.width * right.height - left.width * left.height)) {
    const cx = (box.x + box.width / 2) * detectorGrid;
    const cy = (box.y + box.height / 2) * detectorGrid;
    const column = Math.min(detectorGrid - 1, Math.floor(cx));
    const row = Math.min(detectorGrid - 1, Math.floor(cy));
    const cell = row * detectorGrid + column;
    const anchor = occupied[cell]++;
    if (anchor >= detectorAnchors) throw new Error(`More than ${detectorAnchors} objects share a detection cell. Choose a tighter crop or remove overlapping boxes for this image.`);
    const offset = (cell * detectorAnchors + anchor) * fields;
    values[offset] = 1;
    values[offset + 1] = cx - column;
    values[offset + 2] = cy - row;
    values[offset + 3] = Math.sqrt(box.width);
    values[offset + 4] = Math.sqrt(box.height);
    values[offset + 5 + box.label] = 1;
  }
  return values;
}

const sigmoid = (value: number) => 1 / (1 + Math.exp(-value));

export function decodeDetections(data: ArrayLike<number>, classes: number, minScore = 0.005, nms = 0.5) {
  const fields = detectionFields(classes);
  const boxes: DetectedBox[] = [];
  for (let offset = 0; offset + fields <= data.length; offset += fields) {
    const objectness = sigmoid(data[offset]);
    if (objectness < minScore) continue;
    const cell = Math.floor(offset / fields / detectorAnchors);
    const centerX = (sigmoid(data[offset + 1]) + cell % detectorGrid) / detectorGrid;
    const centerY = (sigmoid(data[offset + 2]) + Math.floor(cell / detectorGrid)) / detectorGrid;
    const width = sigmoid(data[offset + 3]) ** 2;
    const height = sigmoid(data[offset + 4]) ** 2;
    const bounds = boundedBox({ x: centerX - width / 2, y: centerY - height / 2 }, { x: centerX + width / 2, y: centerY + height / 2 });
    if (bounds.width < 0.003 || bounds.height < 0.003) continue;
    let best = 0;
    for (let index = 1; index < classes; index++) if (data[offset + 5 + index] > data[offset + 5 + best]) best = index;
    const score = objectness * sigmoid(data[offset + 5 + best]);
    if (Number.isFinite(score) && score >= minScore) boxes.push({ ...bounds, label: best, score });
  }
  return suppressBoxes(boxes, nms, 70);
}
