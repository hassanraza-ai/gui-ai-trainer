import type { CSSProperties } from 'react';
import type { Label } from '../domain';
import type { DetectedBox, DetectionTarget } from '../detection/metrics';

export function DetectedObjects({ predicted, expected, labels }: { predicted: DetectedBox[]; expected?: DetectionTarget[]; labels: Label[] }) {
  return <>
    {expected?.map((box, index) => <span className="detection-outline expected" style={position(box, '#fff')} key={index}
      aria-label={`Actual ${labels[box.label]?.name ?? 'object'}`} />)}
    {predicted.map((box, index) => <span className="detection-outline" style={position(box, labels[box.label]?.color ?? 'var(--accent)')} key={index}>
      <span className="detection-name">{labels[box.label]?.name ?? 'Object'} {Math.round(100 * box.score)}%</span>
    </span>)}
  </>;
}

function position(box: DetectionTarget, color: string): CSSProperties {
  return { top: `${box.y * 100}%`, left: `${box.x * 100}%`, width: `${box.width * 100}%`, height: `${box.height * 100}%`, borderColor: color };
}
