import type { BoxAnnotation, Label } from '../domain';
import type { DetectionTarget } from './metrics';
import { detectionFields, detectorAnchors, detectorGrid } from './decode.mjs';
export { decodeDetections, detectionFields, detectorAnchors, detectorGrid } from './decode.mjs';

export const detectorImageSize = 224;
export const detectorFeatures = 576;
export const detectionShape = [detectorGrid, detectorGrid, detectorFeatures];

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
