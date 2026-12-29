export type Course = { kind: 'course'; tiles: string };
export type Custom = {
  kind: 'custom'; name: string; actions: string[];
  states: { name: string; moves: [number, number, 'play' | 'win' | 'loss'][] }[];
};
export type Game = { kind: 'sky' } | { kind: 'road' } | Course | Custom;
export const starter: Course = { kind: 'course', tiles: [
  'S..#....', '.#.#.!!.', '.#...#..', '.!!#.#..', '...#...G',
].join('') };
export const example: Custom = {
  kind: 'custom', name: 'Crystal vault', actions: ['Take key', 'Open door'],
  states: [
    { name: 'Courtyard', moves: [[1, 1, 'play'], [0, -4, 'loss']] },
    { name: 'Holding key', moves: [[1, -1, 'play'], [1, 10, 'win']] },
  ],
};
export const actions = (g: Game) => g.kind === 'sky' ? ['Glide', 'Lift'] : g.kind === 'road' ?
  ['Left', 'Straight', 'Right'] : g.kind === 'course' ? ['Up', 'Right', 'Down', 'Left'] : g.actions;
export const title = (g: Game) => g.kind === 'sky' ? 'Sky Courier' : g.kind === 'road' ? 'Switchback' :
  g.kind === 'course' ? 'Course builder' : g.name;
export const limit = (g: Game) => g.kind === 'course' ? 60 : g.kind === 'custom' ? 100 : 80;
export type Frame = {
  p: number; speed: number; target: number; tick: number; score: number;
  end: 'play' | 'win' | 'loss' | 'timeout'; last: number;
};

export function random(seed: number) {
  let x = seed >>> 0;
  return () => {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    return x / 4294967296;
  };
}

function neighbor(p: number, a: number) {
  if ((a === 1 && p % 8 === 7) || (a === 3 && p % 8 === 0)) return p;
  const next = p + [-8, 1, 8, -1][a];
  return next < 0 || next >= 40 ? p : next;
}

export function courseError(tiles: string) {
  if (!/^[SG.!#]{40}$/.test(tiles) || tiles.split('S').length !== 2 || tiles.split('G').length !== 2)
    return 'Place one start and one finish on the 8 × 5 course.';
  const seen = new Set([tiles.indexOf('S')]);
  for (const p of seen) {
    for (let a = 0; a < 4; a++) {
      const n = neighbor(p, a);
      if (tiles[n] === 'G') return '';
      if (tiles[n] === '.') seen.add(n);
    }
  }
  return 'Clear a path from start to finish around walls and hazards.';
}

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const turn = (rng: () => number) => Math.floor(rng() * 3) - 1;
export function reset(g: Game, rng: () => number): Frame {
  return {
    p: g.kind === 'course' ? g.tiles.indexOf('S') : g.kind === 'sky' ? 8 : g.kind === 'road' ? 6 : 0,
    speed: 0, target: g.kind === 'sky' ? 5 + Math.floor(rng() * 7) : 6 + turn(rng),
    tick: 0, score: 0, end: 'play', last: -1,
  };
}

// Observations are also the public keys used by exported controllers.
export function observe(g: Game, f: Frame) {
  if (g.kind === 'sky') return [f.p, f.speed, f.target, 5 - f.tick % 5].join(',');
  if (g.kind === 'road') return [f.p, f.target].join(',');
  return g.kind === 'course' ? String(f.p) : g.states[f.p].name;
}

// Mutate just one frame per simulation. Only playback needs to copy frames.
export function step(g: Game, f: Frame, a: number, rng: () => number) {
  if (f.end !== 'play') return 0;
  f.tick++;
  f.last = a;
  let reward: number;
  if (g.kind === 'sky') {
    f.speed = clamp(f.speed + (a ? 1 : -1), -2, 2);
    f.p += f.speed;
    const gap = Math.abs(f.p - f.target);
    const gate = f.tick % 5 === 0;
    if (f.p < 0 || f.p > 16 || (gate && gap > 3)) {
      f.end = 'loss';
      reward = -6;
    } else {
      reward = 1 - gap * 0.22;
      if (gate) {
        f.score++;
        reward += 4;
        f.target = clamp(f.target + Math.floor(rng() * 9) - 4, 4, 12);
      }
    }
  } else if (g.kind === 'road') {
    f.p += a - 1;
    const gap = Math.abs(f.p - f.target);
    if (gap > 2) {
      f.end = 'loss';
      reward = -5;
    } else {
      f.score++;
      reward = 1 - gap * 0.35;
      f.target = clamp(f.target + turn(rng), 3, 9);
    }
  } else if (g.kind === 'course') {
    const n = neighbor(f.p, a);
    const blocked = n === f.p || g.tiles[n] === '#';
    if (!blocked) f.p = n;
    if (g.tiles[n] === 'G') f.end = 'win';
    if (g.tiles[n] === '!') f.end = 'loss';
    reward = f.end === 'win' ? 20 : f.end === 'loss' ? -8 : blocked ? -1 : -0.15;
    f.score += reward;
  } else {
    const [next, points, end] = g.states[f.p].moves[a];
    f.p = next;
    f.end = end;
    reward = points;
    f.score += points;
  }
  if (f.tick >= limit(g) && f.end === 'play') f.end = g.kind === 'road' || g.kind === 'sky' ? 'win' : 'timeout';
  return reward;
}
