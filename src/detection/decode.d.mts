import type { Bounds } from './boxes';
import type { DetectedBox } from './metrics';

export const detectorGrid: 7;
export const detectorAnchors: 3;
export function detectionFields(classes: number): number;
export function overlap(a: Bounds, b: Bounds): number;
export function suppressBoxes(boxes: DetectedBox[], threshold: number, limit?: number): DetectedBox[];
export function decodeDetections(data: ArrayLike<number>, classes: number, minScore?: number, nms?: number): DetectedBox[];
