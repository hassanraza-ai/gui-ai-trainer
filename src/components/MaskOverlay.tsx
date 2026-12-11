import { useEffect, useRef } from 'react';
import type { Label } from '../domain';
import { maskGrid } from '../segmentation/masks';

export function MaskOverlay({ mask, labels }: { mask: number[]; labels: Label[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    const colors = labels.map(label => {
      const rgb = Number.parseInt(label.color.slice(1), 16);
      return [rgb >> 16 & 255, rgb >> 8 & 255, rgb & 255, 140];
    });
    const output = context.createImageData(maskGrid, maskGrid);
    mask.forEach((label, index) => {
      const color = colors[label - 1];
      if (color) output.data.set(color, index * 4);
    });
    context.putImageData(output, 0, 0);
  }, [mask, labels]);
  return <canvas ref={canvas} width={maskGrid} height={maskGrid} className="segmentation-overlay" aria-hidden="true" />;
}
