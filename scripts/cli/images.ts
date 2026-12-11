import type { createCanvas as createCanvasType, loadImage as loadImageType } from '@napi-rs/canvas';

export async function imageReader() {
  let canvas: { createCanvas: typeof createCanvasType; loadImage: typeof loadImageType };
  try { canvas = await import('@napi-rs/canvas'); }
  catch { throw new Error('Image training requires the optional @napi-rs/canvas package.'); }
  return async (blob: Blob, size: number) => {
    const image = await canvas.loadImage(Buffer.from(await blob.arrayBuffer()));
    const ctx = canvas.createCanvas(size, size).getContext('2d');
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, size, size);
    const side = Math.min(image.width, image.height);
    ctx.drawImage(image, (image.width - side) / 2, (image.height - side) / 2, side, side, 0, 0, size, size);
    const pixels = ctx.getImageData(0, 0, size, size).data;
    const rgb = new Float32Array(size * size * 3);
    for (let index = 0; index < size * size; index++) {
      for (let channel = 0; channel < 3; channel++) rgb[index * 3 + channel] = pixels[index * 4 + channel] / 255;
    }
    return rgb;
  };
}
