import type { Label, PosePoint, Prediction } from '../domain';

export const landmarkNames = [
  'Nose', 'Left eye', 'Right eye', 'Left ear', 'Right ear', 'Left shoulder', 'Right shoulder',
  'Left elbow', 'Right elbow', 'Left wrist', 'Right wrist', 'Left hip', 'Right hip',
  'Left knee', 'Right knee', 'Left ankle', 'Right ankle',
];
export const poseLimit = 24;
export const poseThreshold = 0.1;

export function poseTargets(points: PosePoint[], labels: Label[]) {
  const byLabel = new Map(points.map(point => [point.labelId, point]));
  return labels.flatMap(label => {
    const point = byLabel.get(label.id);
    return point ? [point.x, point.y] : [-1, -1];
  });
}

export function poseMetrics(items: Prediction[], count: number) {
  const perLandmark = Array.from({ length: count }, (_, index) => {
    const offset = index * 2;
    let support = 0;
    let correct = 0;
    let error = 0;
    for (const { actual, values } of items) {
      if (!(actual[offset] >= 0) || !Number.isFinite(values[offset + 1])) continue;
      const distance = Math.hypot(actual[offset] - values[offset], actual[offset + 1] - values[offset + 1]) / Math.SQRT2;
      support++;
      correct += Number(distance <= poseThreshold);
      error += distance;
    }
    return { support, correct, error, pck: support ? correct / support : null };
  });
  const support = perLandmark.reduce((total, point) => total + point.support, 0);
  return {
    perLandmark,
    pck: support ? perLandmark.reduce((total, point) => total + point.correct, 0) / support : null,
    error: support ? perLandmark.reduce((total, point) => total + point.error, 0) / support : null,
  };
}
