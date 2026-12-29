import { actions, observe, random, reset, step, type Frame, type Game } from './world';

export type Method = 'q' | 'sarsa' | 'mc';
export type Settings = { method: Method; seed: number; episodes: number; explore: number; lite: boolean };
export const defaults: Settings = { method: 'q', seed: 42, episodes: 1200, explore: 0.35, lite: false };
export type Values = [string, number[]][];
export type Checkpoint = { game: Game; settings: Settings; count: number; values: Values };
export type Result = { score: number; wins: number };
export type Progress = {
  count: number; recent: number; curve: number[]; frames: Frame[];
  baseline: Result; agent: Result; states: number; checkpoint?: Checkpoint;
};

export function greedy(row?: number[]) {
  if (!row) return 0;
  let best = 0;
  for (let i = 1; i < row.length; i++) if (row[i] > row[best]) best = i;
  return best;
}
export function update(row: number[], action: number, target: number) {
  row[action] += 0.25 * (target - row[action]);
}
const gamma = 0.94;
export function trainEpisode(game: Game, settings: Settings, table: Map<string, number[]>, index: number, epsilon: number) {
  const rng = random(settings.seed + Math.imul(index + 1, 2654435761));
  const choice = random((settings.seed ^ 0x8badf00d) + Math.imul(index, 1597334677));
  const f = reset(game, rng);
  const width = actions(game).length;
  const read = () => {
    const key = observe(game, f);
    let row = table.get(key);
    if (!row) { row = Array<number>(width).fill(0); table.set(key, row); }
    return row;
  };
  const select = (row: number[]) => choice() < epsilon ? Math.floor(choice() * width) : greedy(row);
  let row = read(), a = select(row), total = 0;
  const path: { row: number[]; a: number; r: number; first: boolean }[] = [];
  while (f.end === 'play') {
    const r = step(game, f, a, rng);
    total += r;
    const next = f.end === 'play' ? read() : undefined;
    const b = next ? select(next) : 0;
    if (settings.method === 'mc') {
      // Distinguish visits by the row identity and action within this episode.
      const first = !path.some(item => item.row === row && item.a === a);
      path.push({ row, a, r, first });
    } else {
      const future = next ? next[settings.method === 'q' ? greedy(next) : b] : 0;
      update(row, a, r + gamma * future);
    }
    if (!next) break;
    row = next;
    a = b;
  }
  let value = 0;
  for (let i = path.length - 1; i >= 0; i--) {
    const item = path[i];
    value = item.r + gamma * value;
    if (item.first) update(item.row, item.a, value);
  }
  return total;
}

export const trials = 16;
export function testSeed(seed: number, trial: number) {
  return ((seed ^ 0x5766cafe) + Math.imul(trial, 2246822519)) >>> 0;
}
export function evaluate(game: Game, seed: number, table?: Map<string, number[]>) {
  let score = 0, wins = 0;
  const frames: Frame[] = [];
  const width = actions(game).length;
  for (let trial = 0; trial < trials; trial++) {
    const rng = random(testSeed(seed, trial));
    const choice = random(testSeed(seed, trial) ^ 0x89dc23bf);
    const f = reset(game, rng);
    if (!trial) frames.push({ ...f });
    while (f.end === 'play') {
      const a = table ? greedy(table.get(observe(game, f))) : Math.floor(choice() * width);
      step(game, f, a, rng);
      if (!trial) frames.push({ ...f });
    }
    if (f.end === 'win') wins++;
    score += f.score;
  }
  return { result: { score: score / trials, wins }, frames };
}

export function session(game: Game, settings: Settings, prior?: Checkpoint) {
  const table = new Map((prior?.values ?? []).map(([k, v]) => [k, v.slice()]));
  const start = prior?.count ?? 0;
  const baseline = evaluate(game, settings.seed).result;
  const curve: number[] = [];
  const batch = Math.ceil(settings.episodes / 40);
  let count = 0;
  return function advance(): Progress {
    const size = Math.min(batch, settings.episodes - count);
    let recent = 0;
    for (let i = 0; i < size; i++, count++) {
      const epsilon = settings.explore * (1 - 0.95 * count / settings.episodes);
      recent += trainEpisode(game, settings, table, start + count, epsilon);
    }
    recent /= size;
    curve.push(recent);
    const { result: agent, frames } = evaluate(game, settings.seed, table);
    return {
      count, baseline, agent, recent, frames, states: table.size, curve: curve.slice(),
      checkpoint: count === settings.episodes ? { game, settings, count: start + count, values: [...table] } : undefined,
    };
  };
}
