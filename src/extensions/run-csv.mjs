export function exportReport(input) {
  const { metrics } = JSON.parse(input);
  const fields = ['epoch', 'loss', 'valLoss', 'score', 'valScore', 'learningRate', 'seconds', 'samplesPerSecond'];
  return [fields.join(','), ...metrics.map(metric => fields.map(key => metric[key] ?? '').join(','))].join('\n') + '\n';
}
