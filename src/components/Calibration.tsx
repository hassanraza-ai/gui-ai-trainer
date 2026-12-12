const percent = (value: number) => `${(100 * value).toFixed(1)}%`;

export function Calibration({ buckets }: { buckets: { total: number; correct: number; confidence: number }[] }) {
  const points = buckets.flatMap((bucket, index) => bucket.total ? [{
    index, total: bucket.total, confidence: bucket.confidence / bucket.total, accuracy: bucket.correct / bucket.total,
  }] : []);

  return <section className="panel padding">
    <div className="section-title"><div><h2>Confidence calibration</h2>
      <p>Each point compares mean confidence with observed accuracy. The diagonal represents a perfect match.</p></div></div>
    <div className="calibration-chart" role="img" aria-label="Confidence versus observed accuracy. Exact values are available in the table below.">
      <span className="calibration-y">Accuracy ↑</span>
      <div className="calibration-plot" aria-hidden="true">
        {points.map(point => <span key={point.index} style={{ left: `${point.confidence * 100}%`, bottom: `${point.accuracy * 100}%` }}
          title={`${percent(point.confidence)} confidence, ${percent(point.accuracy)} accuracy, ${point.total} examples`} />)}
      </div>
      <span className="calibration-x">Confidence →</span>
    </div>
    <details className="top-gap"><summary>View calibration bins</summary>
      <div className="table-wrap"><table aria-label="Confidence calibration bins"><thead><tr>
        <th scope="col">Confidence bin</th><th scope="col">Examples</th><th scope="col">Mean confidence</th><th scope="col">Observed accuracy</th>
      </tr></thead><tbody>{points.map(point => <tr key={point.index}>
        <th scope="row">{point.index * 10}–{(point.index + 1) * 10}%</th>
        <td>{point.total}</td><td>{percent(point.confidence)}</td><td>{percent(point.accuracy)}</td>
      </tr>)}</tbody></table></div>
    </details>
  </section>;
}
