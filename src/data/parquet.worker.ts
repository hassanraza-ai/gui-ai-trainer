import { readParquet } from './parquet';
import { errorMessage } from '../domain';

const scope = self as DedicatedWorkerGlobalScope;
scope.onmessage = (event: MessageEvent<{ file: File; columns: string[] }>) => {
  void readParquet(event.data.file, event.data.columns).then(
    table => scope.postMessage({ table }),
    error => scope.postMessage({ error: errorMessage(error) }),
  );
};
