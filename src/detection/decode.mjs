export const detectorGrid = 7;
export const detectorAnchors = 3;
export const detectionFields = classes => 5 + classes;

const sigmoid = value => 1 / (1 + Math.exp(-value));
const clamp = value => Math.min(1, Math.max(0, value));

export function overlap(a, b) {
  const width = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
  const height = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
  const intersection = width * height;
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}

export function suppressBoxes(boxes, threshold, limit = 100) {
  const retained = [];
  for (const box of [...boxes].sort((a, b) => b.score - a.score)) {
    if (retained.some(item => item.label === box.label && overlap(item, box) > threshold)) continue;
    retained.push(box);
    if (retained.length === limit) break;
  }
  return retained;
}

export function decodeDetections(data, classes, minScore = 0.005, nms = 0.5) {
  const fields = detectionFields(classes);
  const boxes = [];
  for (let offset = 0; offset + fields <= data.length; offset += fields) {
    const objectness = sigmoid(data[offset]);
    if (objectness < minScore) continue;
    const cell = Math.floor(offset / fields / detectorAnchors);
    const centerX = (sigmoid(data[offset + 1]) + cell % detectorGrid) / detectorGrid;
    const centerY = (sigmoid(data[offset + 2]) + Math.floor(cell / detectorGrid)) / detectorGrid;
    const halfWidth = sigmoid(data[offset + 3]) ** 2 / 2;
    const halfHeight = sigmoid(data[offset + 4]) ** 2 / 2;
    const x = clamp(centerX - halfWidth);
    const y = clamp(centerY - halfHeight);
    const width = clamp(centerX + halfWidth) - x;
    const height = clamp(centerY + halfHeight) - y;
    if (width < 0.003 || height < 0.003) continue;
    let label = 0;
    for (let index = 1; index < classes; index++) if (data[offset + 5 + index] > data[offset + 5 + label]) label = index;
    const score = objectness * sigmoid(data[offset + 5 + label]);
    if (Number.isFinite(score) && score >= minScore) boxes.push({ x, y, width, height, label, score });
  }
  return suppressBoxes(boxes, nms, 70);
}
