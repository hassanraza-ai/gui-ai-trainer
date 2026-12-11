import type { Backbone } from '../domain';
import manifest from './backbone-manifest.json';

export const backboneNames: Record<Backbone, string> = {
  'mobilenet-v3-small': 'MobileNetV3-Small',
  'efficientnet-lite0': 'EfficientNet-Lite0',
};

export const backbones = manifest;

export const backboneFile = (id: Backbone) => `${id}-v1.onnx`;

export async function backboneBytes(id: Backbone, baseUrl = document.baseURI): Promise<ArrayBuffer> {
  // The versions are immutable and shared by training, inference and exporters.
  const response = await fetch(new URL(`backbones/${backboneFile(id)}`, baseUrl));
  if (!response.ok) throw new Error(`Could not load ${backboneNames[id]}. Connect to the internet once to download the pretrained weights.`);
  const bytes = await response.arrayBuffer();
  if (bytes.byteLength !== backbones[id].bytes) throw new Error('The downloaded backbone is incomplete. Reload Forge and retry.');
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), byte => byte.toString(16).padStart(2, '0')).join('');
  if (hash !== backbones[id].sha256) throw new Error('The downloaded backbone failed its integrity check.');
  return bytes;
}
