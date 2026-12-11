import { digest, putAsset } from '../data/db';
import { errorMessage, makeLabel, uid, type Project, type Sample } from '../domain';
import { decodeMono, sampleRate } from './spectrum.mjs';

export const audioAccept = 'audio/*,.wav,.mp3,.ogg,.m4a,.flac,.webm';
const headerBytes = 44;
const wavBytes = headerBytes + sampleRate * 2;

export function wavClip(pcm: Float32Array) {
  const buffer = new ArrayBuffer(wavBytes);
  const view = new DataView(buffer);
  const data = new Uint8Array(buffer);
  const encoder = new TextEncoder();
  for (const [position, text] of [[0, 'RIFF'], [8, 'WAVEfmt '], [36, 'data']] as const) data.set(encoder.encode(text), position);
  view.setUint32(4, wavBytes - 8, true);
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  view.setUint32(40, sampleRate * 2, true);
  for (let index = 0; index < sampleRate; index++) {
    const value = Math.max(-1, Math.min(1, pcm[index] ?? 0));
    view.setInt16(headerBytes + 2 * index, value > 0 ? Math.round(value * 32767) : Math.round(value * 32768), true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

export async function readClip(blob: Blob) {
  const view = new DataView(await blob.arrayBuffer());
  if (view.byteLength !== wavBytes || view.getUint32(0) !== 0x52494646 ||
      view.getUint32(8) !== 0x57415645 || view.getUint32(12) !== 0x666d7420 ||
      view.getUint32(16, true) !== 16 || view.getUint16(20, true) !== 1 ||
      view.getUint16(22, true) !== 1 || view.getUint32(24, true) !== sampleRate ||
      view.getUint16(34, true) !== 16 || view.getUint32(36) !== 0x64617461 ||
      view.getUint32(40, true) !== sampleRate * 2) throw new Error('Invalid Forge audio clip.');
  return Float32Array.from({ length: sampleRate }, (_, index) => view.getInt16(headerBytes + 2 * index, true) / 32768);
}

export async function canonicalClip(input: Blob) {
  if (input.size === wavBytes && input.type === 'audio/wav') {
    try { await readClip(input); return input; }
    catch { /* Decode other WAV headers using the browser. */ }
  }
  return wavClip(await decodeMono(input));
}

interface InputClip { blob: Blob; name: string; path?: string; label?: string }
export async function importClips(project: Project, entries: InputClip[], fallback: string, progress?: (count: number) => void) {
  const labels = [...project.labels];
  const items: Sample[] = [];
  const hashes = new Set(project.samples.map(sample => sample.hash));
  const errors: string[] = [];
  let duplicates = 0;
  if (entries.length > 5000) throw new Error('Import up to 5,000 clips at a time.');
  for (const [index, entry] of entries.entries()) {
    try {
      const blob = await canonicalClip(entry.blob);
      const hash = await digest(blob);
      if (hashes.has(hash)) { duplicates++; continue; }
      const group = entry.path?.split('/').at(-2);
      const name = (entry.label || fallback || group)?.trim().slice(0, 70);
      let label = name ? labels.find(item => item.name.toLowerCase() === name.toLowerCase()) : undefined;
      if (name && !label) {
        label = makeLabel(name, labels.length);
        labels.push(label);
      }
      await putAsset(blob, hash);
      hashes.add(hash);
      items.push({ id: uid(), hash, name: entry.name, mime: blob.type, labels: label ? [label.id] : [], bytes: blob.size,
        group, addedAt: new Date().toISOString(), split: 'train' });
    } catch (error) { errors.push(`${entry.name}. ${errorMessage(error)}`); }
    finally { progress?.(index + 1); }
  }
  return { labels, items, errors, duplicates };
}

export async function sampleClips(project: Project) {
  const entries: InputClip[] = [];
  for (let index = 0; index < 60; index++) {
    const category = index % 3;
    const label = ['Low beep', 'High beep', 'Background'][category];
    const pitch = (category === 0 ? 380 : 1400) + (index % 17) * 7;
    const offset = 1800 + (index * 103) % 5400;
    let seed = index + 29;
    const pcm = Float32Array.from({ length: sampleRate }, (_, at) => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const noise = (seed / 4294967296 - 0.5) * 0.017;
      const phase = (at - offset) / 6400;
      const envelope = phase > 0 && phase < 1 ? Math.sin(phase * Math.PI) ** 0.6 : 0;
      const tone = Math.sin(2 * Math.PI * pitch * at / sampleRate) * envelope * (0.3 + (index % 7) * 0.035);
      return noise + (category === 2 ? 0 : tone);
    });
    entries.push({ name: `${label.toLowerCase().replaceAll(' ', '-')}-${index + 1}.wav`, label, blob: wavClip(pcm) });
  }
  return importClips(project, entries, '');
}
