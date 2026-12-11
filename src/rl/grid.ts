export const size = 6;
export const states = size * size;
export const directions = ['up', 'right', 'down', 'left'] as const;
export const startState = 0;
export const goal = 35;

export const environments = {
  maze: { name: 'Maze', walls: new Set([7, 8, 14, 20, 21, 26, 29]), penalties: new Set([5, 16, 24]) },
  crossing: { name: 'Penalty crossing', walls: new Set<number>(), penalties: new Set([12, 13, 14, 15, 16, 19, 25]) },
};
export type Environment = keyof typeof environments;

export type GameCell = 'wall' | 'penalty' | 'goal' | 'open';
export type Episode = { number: number; reward: number; steps: number; reached: boolean };
export type Policy = { q: number[]; seed: number; environment: Environment };

export function cell(environment: Environment, state: number): GameCell {
  const { walls, penalties } = environments[environment];
  if (walls.has(state)) return 'wall';
  if (penalties.has(state)) return 'penalty';
  if (state === goal) return 'goal';
  return 'open';
}

export function move(environment: Environment, state: number, direction: number) {
  const { walls, penalties } = environments[environment];
  let x = state % size;
  let y = Math.floor(state / size);
  if (direction === 0) y--;
  else if (direction === 1) x++;
  else if (direction === 2) y++;
  else x--;
  const attempt = y * size + x;
  const blocked = x < 0 || x >= size || y < 0 || y >= size || walls.has(attempt);
  const next = blocked ? state : attempt;
  const reached = next === goal;
  const reward = reached ? 1 : penalties.has(next) ? -0.3 : blocked ? -0.08 : -0.02;
  return { state: next, reward, reached };
}

export function bestAction(q: ArrayLike<number>, state: number) {
  let best = 0;
  for (let action = 1; action < directions.length; action++) {
    if (q[state * directions.length + action] > q[state * directions.length + best]) best = action;
  }
  return best;
}

export function runEpisode(environment: Environment, q: Float32Array, number: number, random: () => number): Episode {
  let state = startState;
  let reward = 0;
  const epsilon = Math.max(0.03, 0.92 ** number);
  for (let step = 1; step <= 75; step++) {
    const action = random() < epsilon ? Math.floor(random() * directions.length) : bestAction(q, state);
    const next = move(environment, state, action);
    const weight = state * directions.length + action;
    const future = next.reached ? 0 : q[next.state * directions.length + bestAction(q, next.state)];
    q[weight] += 0.25 * (next.reward + 0.94 * future - q[weight]);
    reward += next.reward;
    if (next.reached) return { number, reward, steps: step, reached: true };
    state = next.state;
  }
  return { number, reward, steps: 75, reached: false };
}

export function replay({ q, environment }: Policy) {
  const route = [startState];
  let state = startState;
  for (let index = 0; index < 75; index++) {
    const next = move(environment, state, bestAction(q, state));
    route.push(next.state);
    if (next.reached || route.slice(0, -1).includes(next.state)) break;
    state = next.state;
  }
  return route;
}
