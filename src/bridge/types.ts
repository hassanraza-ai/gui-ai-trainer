import type { Preprocess, Run } from '../domain';

export interface BridgeJobRecord {
  id: string;
  projectId: string;
  run: Run & { preprocess: Preprocess };
}
