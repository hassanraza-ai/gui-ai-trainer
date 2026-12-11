export const sampleRate: number;
export const frames: number;
export const bands: number;
export function logMel(pcm: Float32Array): Float32Array<ArrayBuffer>;
export function decodeMono(blob: Blob): Promise<Float32Array<ArrayBuffer>>;
