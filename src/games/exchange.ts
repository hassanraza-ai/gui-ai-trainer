import { actions, courseError, type Game, type Custom } from './world';
import { greedy, type Checkpoint, type Settings, type Values } from './learn';

export const maxBytes = 1024 * 1024;
type RecordValue = Record<string, unknown>;
function record(value: unknown): RecordValue {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw Error('Expected a JSON object.');
  return value as RecordValue;
}
function numberIn(value: unknown, min: number, max: number, whole = true): value is number {
  return typeof value === 'number' && Number.isFinite(value) && (!whole || Number.isInteger(value)) && value >= min && value <= max;
}
function label(value: unknown) {
  if (typeof value !== 'string' || !/^[\p{L}\p{N} _.-]{1,48}$/u.test(value) || !value.trim() || value !== value.trim())
    throw Error('Use 1–48 letters, numbers, spaces, dots, dashes or underscores per name. Trim surrounding spaces.');
  return value;
}
function checkGame(raw: unknown): Game {
  const g = record(raw);
  if (g.kind === 'sky' || g.kind === 'road') return { kind: g.kind };
  if (g.kind === 'course' && typeof g.tiles === 'string') {
    const reason = courseError(g.tiles);
    if (reason) throw Error(reason);
    return { kind: 'course', tiles: g.tiles };
  }
  if (g.kind !== 'custom') throw Error('Choose sky, road, course or custom as game.kind.');
  if (!Array.isArray(g.actions) || g.actions.length < 2 || g.actions.length > 6) throw Error('Define 2–6 actions.');
  const names = g.actions.map(label);
  if (new Set(names).size !== names.length) throw Error('Each action needs a different name.');
  if (!Array.isArray(g.states) || !g.states.length || g.states.length > 512) throw Error('Define 1–512 states.');
  const size = g.states.length;
  const states: Custom['states'] = g.states.map((value, index) => {
    const s = record(value);
    if (!Array.isArray(s.moves) || s.moves.length !== names.length) throw Error('State ' + index + ' needs one move per action.');
    const moves = s.moves.map((m): Custom['states'][number]['moves'][number] => {
      if (!Array.isArray(m) || m.length !== 3 || !numberIn(m[0], 0, size - 1) ||
          !numberIn(m[1], -100, 100, false) || !['play', 'win', 'loss'].includes(m[2]))
        throw Error('Invalid move in state ' + index + '. Use [next index, reward from −100 to 100, "play" / "win" / "loss"].');
      return [m[0], m[1], m[2]];
    });
    return { name: label(s.name), moves };
  });
  if (new Set(states.map(s => s.name)).size !== size) throw Error('Each state needs a different name.');
  return { kind: 'custom', name: label(g.name), actions: names, states };
}

function validKey(game: Game, key: string) {
  if (game.kind === 'custom') return game.states.some(s => s.name === key);
  const parts = key.split(',').map(Number);
  if (parts.join(',') !== key) return false;
  const [p, v, y, t] = parts;
  if (game.kind === 'course') return parts.length === 1 && numberIn(p, 0, 39) && '.S'.includes(game.tiles[p]);
  if (game.kind === 'road') return parts.length === 2 && numberIn(p, 1, 11) && numberIn(v, 3, 9);
  return parts.length === 4 && numberIn(p, 0, 16) && numberIn(v, -2, 2) && numberIn(y, 4, 12) && numberIn(t, 1, 5);
}

export function parseFile(text: string): { game: Game; checkpoint?: Checkpoint } {
  if (text.length > maxBytes) throw Error('Choose a file up to 1 MiB.');
  let data: RecordValue;
  try { data = record(JSON.parse(text)); } catch { throw Error('Choose a valid Game Lab JSON file.'); }
  if (data.format !== 'forge-game-1' && data.format !== 'forge-agent-1') throw Error('Expected forge-game-1 or forge-agent-1.');
  const game = checkGame(data.game);
  if (data.format === 'forge-game-1') return { game };
  const { method, seed, episodes, explore, lite } = record(data.settings);
  if ((method !== 'q' && method !== 'sarsa' && method !== 'mc') || typeof lite !== 'boolean' ||
      !numberIn(seed, 0, 999999) || !numberIn(episodes, 40, 5000) || !numberIn(explore, 0, 1, false) ||
      !numberIn(data.count, 1, Number.MAX_SAFE_INTEGER - 5000)) throw Error('Invalid training settings in checkpoint.');
  const settings: Settings = { method, seed, episodes, explore, lite };
  const width = actions(game).length;
  if (!Array.isArray(data.values) || !data.values.length || data.values.length > 4096) throw Error('Invalid checkpoint table size.');
  const seen = new Set<string>();
  const values: Values = data.values.map(pair => {
    if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== 'string' || pair[0].length > 48 ||
        seen.has(pair[0]) || !validKey(game, pair[0]) || !Array.isArray(pair[1]) || pair[1].length !== width ||
        !pair[1].every((v: unknown) => numberIn(v, -10000, 10000, false))) throw Error('Invalid state or action values in checkpoint.');
    seen.add(pair[0]);
    return [pair[0], pair[1]];
  });
  return { game, checkpoint: { game, count: data.count, settings, values } };
}

export const gameFile = (game: Game) => JSON.stringify({ format: 'forge-game-1', game }, null, 2);
export function agentFile({ game, settings, count, values }: Checkpoint) {
  return JSON.stringify({ format: 'forge-agent-1', game, settings, count, values });
}
export function controller(cp: Checkpoint) {
  const entries = cp.values.map(([key, row]) => [key, greedy(row)]);
  return [
    '// Forge Game Lab • pass a state name, tile index, or sensor array to act().',
    'export const game = ' + JSON.stringify(cp.game) + ';',
    'export const actions = ' + JSON.stringify(actions(cp.game)) + ';',
    'const policy = new Map(' + JSON.stringify(entries) + ');',
    'export function knows(state) { return policy.has(String(state)); }',
    'export function act(state) { return actions[policy.get(String(state)) ?? 0]; }',
    '',
  ].join('\n');
}
