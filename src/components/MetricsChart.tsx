import { useEffect, useRef } from 'react';

export interface Series { label: string; color: string; values: Array<number | null> }

export function MetricsChart({ series, label, floor, ceiling }: { series: Series[]; label: string; floor?: number; ceiling?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const canvas = element;
    function draw() {
      const bounds = canvas.getBoundingClientRect();
      const width = bounds.width;
      const height = bounds.height;
      if (!width || !height) return;
      const dpi = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(width * dpi);
      canvas.height = Math.round(height * dpi);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(dpi, dpi);
      const style = getComputedStyle(canvas);
      const values = series.flatMap(item => item.values.filter((value): value is number => value !== null && Number.isFinite(value)));
      const low = floor ?? Math.min(...values, 0);
      const high = ceiling ?? Math.max(low + 0.001, ...values) * 1.04;
      const count = Math.max(1, ...series.map(item => item.values.length));
      const left = 49;
      const right = width - 13;
      const bottom = height - 24;
      const top = 12;
      const graphWidth = Math.max(1, right - left);
      const y = (value: number) => bottom - (value - low) / Math.max(0.0000001, high - low) * (bottom - top);
      const x = (index: number) => count === 1 ? left + graphWidth / 2 : left + index / (count - 1) * graphWidth;
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillStyle = style.getPropertyValue('--quiet');
      ctx.strokeStyle = style.getPropertyValue('--line');
      for (let tick = 0; tick < 5; tick++) {
        const value = high - tick / 4 * (high - low);
        const at = y(value);
        ctx.fillText(value.toPrecision(3), 2, at + 4);
        ctx.beginPath(); ctx.moveTo(left, at); ctx.lineTo(right, at); ctx.stroke();
      }
      const epochs = Math.min(count, 6);
      for (let tick = 0; tick < epochs; tick++) {
        const index = Math.round(tick * (count - 1) / Math.max(1, epochs - 1));
        ctx.fillText(String(index + 1), x(index) - 4, height - 7);
      }
      for (const item of series) {
        const color = style.getPropertyValue(item.color) || item.color;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        let drawing = false;
        item.values.forEach((value, index) => {
          if (value === null || !Number.isFinite(value)) { drawing = false; return; }
          if (drawing) ctx.lineTo(x(index), y(value)); else ctx.moveTo(x(index), y(value));
          drawing = true;
        });
        ctx.stroke();
        for (const [index, value] of item.values.entries()) {
          if (value === null || !Number.isFinite(value) || item.values.length > 26) continue;
          ctx.beginPath(); ctx.arc(x(index), y(value), 2.6, 0, Math.PI * 2); ctx.fill();
        }
      }
    }
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    const theme = new MutationObserver(draw);
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    draw();
    return () => { observer.disconnect(); theme.disconnect(); };
  }, [series, floor, ceiling]);
  return <div className="chart-wrap">
    <canvas ref={ref} role="img" aria-label={label} />
    <div className="row-actions chart-legend">{series.map(item => <small key={item.label}><i style={{ backgroundColor: item.color.startsWith('--') ? `var(${item.color})` : item.color }} />{item.label}</small>)}</div>
  </div>;
}
