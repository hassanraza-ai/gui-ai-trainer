import { seeded } from '../data/dataset';
import { directions, runEpisode, states, type Environment, type Episode, type Policy } from './grid';

export type GridOrder = { type: 'start'; episodes: number; seed: number; environment: Environment } | { type: 'cancel' | 'pause' | 'resume' };
export type GridUpdate = { type: 'progress' | 'done'; runs: Episode[]; policy: Policy } | { type: 'paused'; value: boolean };

const scope = self as DedicatedWorkerGlobalScope;
let paused = false;
let stopped = false;
let active = false;
let wake: (() => void) | undefined;

async function train(episodes: number, seed: number, environment: Environment) {
  const random = seeded(seed);
  const q = new Float32Array(states * directions.length);
  const runs: Episode[] = [];
  active = true;
  stopped = false;
  paused = false;
  try {
    for (let number = 1; number <= episodes; number++) {
      while (paused && !stopped) await new Promise<void>(resolve => { wake = resolve; });
      if (stopped) break;
      runs.push(runEpisode(environment, q, number, random));
      if (number % 10 === 0 || number === episodes) {
        scope.postMessage({ type: 'progress', runs: runs.splice(0), policy: { q: Array.from(q), seed, environment } } satisfies GridUpdate);
        await new Promise(resolve => setTimeout(resolve, 8));
      }
    }
    scope.postMessage({ type: 'done', runs, policy: { q: Array.from(q), seed, environment } } satisfies GridUpdate);
  } finally { active = false; }
}

scope.onmessage = ({ data }: MessageEvent<GridOrder>) => {
  if (data.type === 'start') {
    if (!active) void train(data.episodes, data.seed, data.environment);
    return;
  }
  if (!active) return;
  if (data.type === 'cancel') stopped = true;
  paused = data.type === 'pause';
  if (!paused) { wake?.(); wake = undefined; }
  if (data.type !== 'cancel') scope.postMessage({ type: 'paused', value: paused } satisfies GridUpdate);
};
