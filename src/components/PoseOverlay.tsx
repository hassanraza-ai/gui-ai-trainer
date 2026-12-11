import type { Label, PosePoint } from '../domain';

export function PoseOverlay({ labels, points, actual = [], label = 'Annotated pose landmarks' }: {
  labels: Label[];
  points: PosePoint[] | number[];
  actual?: number[];
  label?: string;
}) {
  const locations = new Map(points.flatMap(item => typeof item === 'number' ? [] : [[item.labelId, item] as const]));
  return <svg className="pose-overlay" role="img" aria-label={label} viewBox="0 0 1000 1000" preserveAspectRatio="none">
    {labels.map((landmark, index) => {
      const offset = index * 2;
      const x = typeof points[0] === 'number' ? points[offset] as number : locations.get(landmark.id)?.x;
      const y = typeof points[0] === 'number' ? points[offset + 1] as number : locations.get(landmark.id)?.y;
      const x0 = actual[offset];
      const y0 = actual[offset + 1];
      return <g key={landmark.id}>
        {x0 >= 0 && <circle cx={x0 * 1000} cy={y0 * 1000} r="15" fill="none" stroke="white" strokeWidth="2" vectorEffect="non-scaling-stroke" />}
        {x !== undefined && y !== undefined && x >= 0 && <circle cx={x * 1000} cy={y * 1000} r="11" fill={landmark.color} stroke="#171717" strokeWidth="1.5" vectorEffect="non-scaling-stroke"><title>{landmark.name}</title></circle>}
      </g>;
    })}
  </svg>;
}
