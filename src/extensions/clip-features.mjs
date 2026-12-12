export function transformFeatures(rows) {
  return rows.map(row => row.map(value => Math.max(-3, Math.min(3, value))));
}
