import type { BoxAnnotation, Sample } from '../domain';

export type Point = { x: number; y: number };
export type Bounds = Pick<BoxAnnotation, 'x' | 'y' | 'width' | 'height'>;

export function boundedBox(start: Point, end: Point): Bounds {
  const clamp = (value: number) => Math.min(1, Math.max(0, value));
  const x = clamp(Math.min(start.x, end.x));
  const y = clamp(Math.min(start.y, end.y));
  return { x, y, width: clamp(Math.max(start.x, end.x)) - x, height: clamp(Math.max(start.y, end.y)) - y };
}

export function withBoxes(sample: Sample, boxes: BoxAnnotation[]): Sample {
  return { ...sample, labels: [...new Set(boxes.map(box => box.labelId))], boxes };
}
