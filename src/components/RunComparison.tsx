import { isDetection, isRegression, isSegmentation, isPose, type Run } from '../domain';
import { maskMetrics } from '../segmentation/masks';
import { poseMetrics } from '../pose/points';
import { detectionMetrics } from '../detection/metrics';
import { classification, comparablePredictions, regression } from '../ml/metrics';

const splitName = { train: 'Training', val: 'Validation', test: 'Held-out test' };

function format(value: number | null, places: number, signed = false) {
  if (value === null || !Number.isFinite(value)) return '—';
  const rounded = Number(value.toFixed(places));
  return `${signed && rounded > 0 ? '+' : ''}${rounded.toFixed(places)}`;
}

export function RunComparison({ run, baseline, group, threshold }: { run: Run; baseline: Run; group: string; threshold: number }) {
  const comparison = comparablePredictions(run, baseline, group);
  return <section className="panel padding form-stack" aria-label="Run comparison">
    <h2>Run comparison</h2>
    {'reason' in comparison ? <p className="muted" role="status">{comparison.reason}</p> : <>
      <p className="muted">{splitName[comparison.split]} · {comparison.current.length} matched examples{group && ` · ${group}`}</p>
      <ComparisonTable run={run} baseline={baseline} comparison={comparison} threshold={threshold} />
    </>}
  </section>;
}

function ComparisonTable({ run, baseline, comparison, threshold }: {
  run: Run; baseline: Run; comparison: Extract<ReturnType<typeof comparablePredictions>, { split: unknown }>; threshold: number;
}) {
  const numeric = isRegression(run.task);
  const detection = isDetection(run.task);
  const segmentation = isSegmentation(run.task);
  const pose = isPose(run.task);
  const multi = run.task === 'image-multilabel';
  const places = numeric ? 3 : 1;
  const classificationPair = !pose && !detection && !numeric && !segmentation && {
    current: classification(comparison.current, run.labels.length, multi, threshold),
    previous: classification(comparison.baseline, run.labels.length, multi, threshold),
  };
  const score = (predictions: typeof comparison.current, classified: ReturnType<typeof classification> | false) => {
    if (classified) return [classified.accuracy, classified.precision, classified.recall, classified.macroF1].map(value => 100 * value);
    if (pose) {
      const { pck, error } = poseMetrics(predictions, run.labels.length);
      return [pck, error].map(value => value === null ? null : value * 100);
    }
    if (segmentation) {
      const { meanIou, meanDice, accuracy } = maskMetrics(predictions, run.labels.length);
      return [meanIou, meanDice, accuracy].map(value => value === null ? null : value * 100);
    }
    if (detection) {
      const result = detectionMetrics(predictions.map(item => ({ predicted: item.objects ?? [], expected: item.truth ?? [] })), run.labels.length, threshold);
      return [result.map50 === null ? null : result.map50 * 100, result.map === null ? null : result.map * 100, result.precision * 100, result.recall * 100];
    }
    if (numeric) {
      const result = regression(predictions);
      return [result.mae, result.rmse, result.r2];
    }
    return [];
  };
  const current = score(comparison.current, classificationPair && classificationPair.current);
  const previous = score(comparison.baseline, classificationPair && classificationPair.previous);
  const rows = pose ? ['PCK@0.10', 'Mean landmark error'] : segmentation ? ['Mean foreground IoU', 'Mean foreground Dice', 'Pixel accuracy'] : detection ? ['mAP@0.50', 'mAP@0.50–0.95', 'Precision', 'Recall'] : numeric ? ['MAE', 'RMSE', 'R²'] : [multi ? 'Exact-match accuracy' : 'Accuracy', 'Macro precision', 'Macro recall', 'Macro F1'];

  return <><div className="table-wrap"><table aria-label="Metrics for matched examples"><thead><tr>
    <th scope="col">Metric</th><th scope="col">{baseline.name} <small>(baseline)</small></th>
    <th scope="col">{run.name}</th><th scope="col">Change</th>
  </tr></thead><tbody>{rows.map((label, index) => {
    const before = previous[index];
    const after = current[index];
    const delta = before === null || after === null ? null : after - before;
    const value = (item: number | null) => `${format(item, places)}${!numeric && item !== null ? '%' : ''}`;
    return <tr key={label}><th scope="row">{label}</th><td>{value(before)}</td><td>{value(after)}</td>
      <td>{format(delta, places, true)}{!numeric && delta !== null ? ' pp' : ''}</td></tr>;
  })}<tr><th scope="row">Checkpoint epoch</th><td>{baseline.bestEpoch ?? baseline.checkpoint}</td><td>{run.bestEpoch ?? run.checkpoint}</td><td>—</td></tr>
  </tbody></table></div>
    {classificationPair && <ClassificationChanges run={run} {...classificationPair} />}
  </>;
}

function ClassificationChanges({ run, previous, current }: {
  run: Run;
  previous: ReturnType<typeof classification>;
  current: ReturnType<typeof classification>;
}) {
  let correct = 0;
  let fixed = 0;
  let newErrors = 0;
  let repeated = 0;
  for (const [index, { matched }] of current.examples.entries()) {
    const before = previous.examples[index].matched;
    if (before && matched) correct++;
    else if (before) newErrors++;
    else if (matched) fixed++;
    else repeated++;
  }
  const overlap = [['Correct in both', correct], ['New errors', newErrors], ['Fixed errors', fixed], ['Errors in both', repeated]] as const;
  const delta = (value: number) => `${format(100 * value, 1, true)} pp`;
  return <>
    <div className="table-wrap"><table aria-label="Per-class changes"><thead><tr>
      <th scope="col">Class</th><th scope="col">Examples</th><th scope="col">Δ Precision</th><th scope="col">Δ Recall</th><th scope="col">Δ F1</th>
    </tr></thead><tbody>
      {current.perClass.map((item, index) => {
        const before = previous.perClass[index];
        return <tr key={run.labels[index].id}><th scope="row">{run.labels[index].name}</th><td>{item.support}</td>
          <td>{delta(item.precision - before.precision)}</td><td>{item.support ? delta(item.recall - before.recall) : '—'}</td>
          <td>{delta(item.f1 - before.f1)}</td></tr>;
      })}
    </tbody></table></div>
    <div className="table-wrap"><table aria-label="Paired error overlap"><thead><tr>
      <th scope="col">Outcome</th><th scope="col">Matched examples</th>
    </tr></thead><tbody>
      {overlap.map(([label, count]) => <tr key={label}><th scope="row">{label}</th><td>{count}</td></tr>)}
    </tbody></table></div>
  </>;
}
