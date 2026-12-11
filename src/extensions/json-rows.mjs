export function importCsv(input) {
  const rows = JSON.parse(input.replace(/^\uFEFF/, ''));
  if (!Array.isArray(rows) || rows.length < 1 || rows.length > 10000) throw new Error('Expected 1–10,000 JSON records.');
  const first = rows[0];
  if (!first || typeof first !== 'object' || Array.isArray(first)) throw new Error('Expected JSON objects.');
  const fields = Object.keys(first);
  if (fields.length < 2 || fields.length > 49) throw new Error('Expected 2–49 columns.');
  const escape = value => '"' + String(value ?? '').replaceAll('"', '""') + '"';
  return [fields.map(escape).join(','), ...rows.map(row => {
    if (!row || Object.keys(row).length !== fields.length || !fields.every(key => Object.hasOwn(row, key))) {
      throw new Error('Every row must have the same columns.');
    }
    return fields.map(key => {
      const value = row[key];
      if (value !== null && typeof value === 'object') throw new Error('Use scalar JSON values.');
      return escape(value);
    }).join(',');
  })].join('\n');
}
