import type { Bounds } from './boxes';

export type DetectedBox = Bounds & { label: number; score: number };
export type DetectionTarget = Bounds & { label: number };
export type DetectionExample = { predicted: DetectedBox[]; expected: DetectionTarget[] };

export function overlap(a: Bounds, b: Bounds) {
  const width = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
  const height = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
  const intersection = width * height;
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}

export function suppressBoxes(boxes: DetectedBox[], threshold: number, limit = 100) {
  const retained: DetectedBox[] = [];
  for (const box of boxes.toSorted((a, b) => b.score - a.score)) {
    if (retained.some(item => item.label === box.label && overlap(item, box) > threshold)) continue;
    retained.push(box);
    if (retained.length === limit) break;
  }
  return retained;
}

function matchClass(examples: DetectionExample[], label: number, thresholds: number[], confidence: number) {
  const groundTruth = examples.map(example => example.expected.filter(box => box.label === label));
  const support = groundTruth.reduce((sum, list) => sum + list.length, 0);
  const predictions = examples.flatMap((example, image) => example.predicted.filter(box => box.label === label).map(box => ({ box, image })))
    .sort((a, b) => b.box.score - a.box.score);
  let matchedAtConfidence = 0;
  const predictedAtConfidence = predictions.filter(item => item.box.score >= confidence).length;
  const scores = thresholds.map(threshold => {
    const matched = groundTruth.map(items => new Uint8Array(items.length));
    const pointPrecision: number[] = [];
    const pointRecall: number[] = [];
    let correct = 0;
    predictions.forEach(({ box, image }, predictionIndex) => {
      let best = -1;
      let bestOverlap = threshold;
      groundTruth[image].forEach((target, index) => {
        if (matched[image][index]) return;
        const iou = overlap(box, target);
        if (iou >= bestOverlap) { bestOverlap = iou; best = index; }
      });
      if (best >= 0) {
        matched[image][best] = 1;
        correct++;
      }
      if (threshold === 0.5 && predictionIndex < predictedAtConfidence) matchedAtConfidence = correct;
      pointPrecision.push(correct / (predictionIndex + 1));
      pointRecall.push(correct / (support || 1));
    });
    if (!support) return null;
    for (let index = pointPrecision.length - 2; index >= 0; index--) pointPrecision[index] = Math.max(pointPrecision[index], pointPrecision[index + 1]);
    let total = 0;
    let cursor = 0;
    for (let index = 0; index <= 100; index++) {
      while (cursor < pointRecall.length && pointRecall[cursor] < index / 100) cursor++;
      total += pointPrecision[cursor] ?? 0;
    }
    return total / 101;
  });
  return { label, support, ap50: scores[0], ap: support ? scores.reduce<number>((sum, value) => sum + (value ?? 0), 0) / scores.length : null,
    correct: matchedAtConfidence, predictions: predictedAtConfidence };
}

export function detectionMetrics(examples: DetectionExample[], classes: number, confidence = 0.5) {
  const thresholds = Array.from({ length: 10 }, (_, index) => (50 + 5 * index) / 100);
  const perClass = Array.from({ length: classes }, (_, label) => matchClass(examples, label, thresholds, confidence));
  const measured = perClass.filter(item => item.support > 0);
  const correct = perClass.reduce((sum, item) => sum + item.correct, 0);
  const predictions = perClass.reduce((sum, item) => sum + item.predictions, 0);
  const expected = perClass.reduce((sum, item) => sum + item.support, 0);
  return {
    perClass, expected, predictions,
    map50: measured.length ? measured.reduce((sum, item) => sum + item.ap50!, 0) / measured.length : null,
    map: measured.length ? measured.reduce((sum, item) => sum + item.ap!, 0) / measured.length : null,
    precision: predictions ? correct / predictions : 0,
    recall: expected ? correct / expected : 0,
  };
}
