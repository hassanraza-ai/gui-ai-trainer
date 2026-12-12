import { asyncBufferFromBlob, parquetMetadataAsync, parquetRead, parquetSchema } from 'hyparquet';
import { compressors } from 'hyparquet-compressors';
import { tableFromRows } from './dataset';

const uncompressedLimit = 48n * 1024n * 1024n;

export async function readParquet(blob: Blob, existingColumns: string[] = []) {
  const file = asyncBufferFromBlob(blob);
  const metadata = await parquetMetadataAsync(file, { geoparquet: false });
  if (metadata.num_rows < 1n || metadata.num_rows > 10_000n) throw new Error('Import between 1 and 10,000 rows.');
  const schema = parquetSchema(metadata);
  const fields = schema.children;
  if (fields.length < 2 || fields.length > 49 || fields.some(field => field.children.length || field.element.repetition_type === 'REPEATED')) {
    throw new Error('Choose a Parquet file with 2–49 flat columns.');
  }
  const header = fields.map(field => field.element.name.trim());
  if (header.some(name => !name || name.length > 100) || new Set(header).size !== header.length) {
    throw new Error('Parquet columns need unique names of up to 100 characters.');
  }
  const columns = existingColumns.length ? existingColumns : header;
  const order = columns.map(name => header.indexOf(name));
  if (columns.length !== header.length || order.includes(-1)) throw new Error('This file has different columns. Start a new project to import it.');

  let declaredRows = 0n;
  let decodedBytes = 0n;
  for (const group of metadata.row_groups) {
    if (group.num_rows < 0n || group.columns.length !== fields.length) throw new Error('The Parquet row group is invalid.');
    declaredRows += group.num_rows;
    for (const chunk of group.columns) {
      const column = chunk.meta_data;
      if (chunk.file_path || !column || column.total_uncompressed_size < 0n || column.num_values !== group.num_rows) {
        throw new Error('The Parquet column data is invalid or stored in an external file.');
      }
      decodedBytes += column.total_uncompressed_size;
      if (decodedBytes > uncompressedLimit) throw new Error('Choose a Parquet file that expands to less than 48 MiB.');
    }
  }
  if (declaredRows !== metadata.num_rows) throw new Error('The Parquet row counts disagree.');

  const rows: string[][] = [];
  await parquetRead({ file, metadata, compressors, rowFormat: 'array', geoparquet: false, utf8: false, onComplete: (data: unknown[][]) => {
    for (const [index, row] of data.entries()) {
      rows.push(order.map((position, offset) => {
        const cell = row[position];
        if (cell == null) return '';
        if (typeof cell === 'string' || typeof cell === 'boolean' || (typeof cell === 'number' && Number.isFinite(cell))) return String(cell);
        if (typeof cell === 'bigint' && Number.isSafeInteger(Number(cell))) return String(cell);
        if (cell instanceof Date && Number.isFinite(cell.getTime())) return cell.toISOString();
        throw new Error(`Column “${columns[offset]}” on row ${index + 1} contains a value Forge cannot import.`);
      }));
    }
  } });
  if (rows.length !== Number(metadata.num_rows)) throw new Error('The Parquet file returned an unexpected number of rows.');
  return tableFromRows(columns, rows);
}
