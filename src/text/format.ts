import { digest } from '../data/db';
import manifest from './minilm-manifest.json';

export { cleanText, textFeatures, textLimit, textTokens } from './embedding.mjs';
export const textSource = manifest.source;
export const textModelFile = manifest.model.name;
export const textTokenizerFile = manifest.tokenizer.name;
export const textModelBytes = manifest.model.bytes + manifest.tokenizer.bytes;
export const textHashes = {
  [textModelFile]: manifest.model.sha256,
  [textTokenizerFile]: manifest.tokenizer.sha256,
};

export async function textAsset(name: keyof typeof textHashes, baseUrl = document.baseURI) {
  const response = await fetch(new URL(`backbones/${name}`, baseUrl));
  if (!response.ok) throw new Error('Could not load MiniLM. Connect once to cache its pretrained files.');
  const bytes = await response.arrayBuffer();
  if (await digest(bytes) !== textHashes[name]) throw new Error('A MiniLM file failed its integrity check.');
  return bytes;
}
