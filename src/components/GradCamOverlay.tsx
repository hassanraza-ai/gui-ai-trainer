import { useEffect, useRef, useState } from 'react';
import { imageCanvas } from '../data/dataset';
import type { Heatmap } from '../ml/protocol';

export function GradCamOverlay({ image, size, map, label }: { image: Blob; size: number; map: Heatmap; label: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [state, setState] = useState<'loading' | 'ready' | 'error'>('loading');
  const positive = map.values.some(value => value > 0);

  useEffect(() => {
    let canceled = false;
    void imageCanvas(image, size).then(crop => {
      if (canceled) return;
      const context = canvas.current?.getContext('2d');
      const overlay = document.createElement('canvas');
      overlay.width = map.width;
      overlay.height = map.height;
      const layer = overlay.getContext('2d');
      if (!context || !layer) throw new Error('Canvas drawing is unavailable.');
      const pixels = layer.createImageData(map.width, map.height);
      map.values.forEach((value, index) => {
        pixels.data.set([230, 159, 0, Math.round(218 * value)], 4 * index);
      });
      layer.putImageData(pixels, 0, 0);
      context.drawImage(crop, 0, 0);
      context.drawImage(overlay, 0, 0, size, size);
      setState('ready');
    }).catch(() => { if (!canceled) setState('error'); });
    return () => { canceled = true; };
  }, [image, size, map]);

  return <figure className="grad-cam">
    <canvas ref={canvas} width={size} height={size} role="img" aria-label={`Grad-CAM heatmap for ${label}`} hidden={state !== 'ready'} />
    <figcaption role="status">{state === 'error' ? 'Could not draw the explanation.' : state === 'loading' ? 'Drawing the explanation…' :
      positive ? `Grad-CAM for ${label}. Brighter areas contributed more to the class score on this crop.` : `Grad-CAM found no positive contribution to the ${label} score.`}</figcaption>
  </figure>;
}
