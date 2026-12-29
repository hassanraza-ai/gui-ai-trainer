import { expect, test } from 'vitest';
import { actions, courseError, example, observe, random, reset, starter, step, type Game } from '../src/games/world';
import { defaults, evaluate, greedy, session, trainEpisode, update, type Checkpoint, type Method } from '../src/games/learn';
import { agentFile, controller, gameFile, parseFile } from '../src/games/exchange';

function practice(game: Game, method: Method = 'q', episodes = 1200, prior?: Checkpoint) {
  const next = session(game, { ...defaults, method, episodes }, prior);
  let r = next();
  while (!r.checkpoint) r = next();
  return { ...r, saved: r.checkpoint };
}

for (const method of ['q','sarsa','mc'] as const) {
  test(method + ' beats random on shared test runs with normal and Lite budgets', () => {
    for (const game of [{ kind:'sky' }, { kind:'road' }, starter, example] satisfies Game[]) {
      for (const episodes of [800, 1200]) {
        const r = practice(game, method, episodes);
        expect(r.agent.score).toBeGreaterThan(r.baseline.score);
        expect(r.agent.wins).toBeGreaterThan(0);
        expect(r.frames.at(-1)?.end).not.toBe('play');
        expect(r.curve.length).toBeLessThanOrEqual(40);
        expect(r.states).toBeLessThanOrEqual(4096);
        expect(parseFile(agentFile(r.saved)).checkpoint).toEqual(r.saved);
      }
    }
  });
}

test('updates include terminal rewards exactly once and never bootstrap after a loss', () => {
  const row = [0, 1];
  update(row, 0, 8);
  expect(row).toEqual([2, 1]);
  const table = new Map([['Courtyard', [0, 12]]]);
  expect(trainEpisode(example, defaults, table, 0, 0)).toBe(-4);
  expect(table.get('Courtyard')).toEqual([0, 8]);
  const rng = random(1);
  const f = reset(example, rng);
  expect(observe(example, f)).toBe('Courtyard');
  for (let i = 0; i < 100; i++) step(example, f, 0, rng);
  expect(f.end).toBe('timeout');
  expect(step(example, f, 1, rng)).toBe(0);
  expect(f.tick).toBe(100);
});

test('policies repeat for a seed, restore independently, and continue with more practice', () => {
  const a = practice({kind:'sky'}, 'q', 200);
  expect(practice({kind:'sky'}, 'q', 200)).toEqual(a);
  const before = agentFile(a.saved);
  const cp = parseFile(before).checkpoint!;
  expect(evaluate(cp.game, cp.settings.seed, new Map(cp.values)).frames).toEqual(a.frames);
  expect(practice(cp.game, 'q', 40, cp).saved.count).toBe(240);
  expect(agentFile(cp)).toBe(before);
});

test('invalid game rules, unreachable courses, duplicate keys and corrupted agents are refused', () => {
  expect(courseError(starter.tiles)).toBe('');
  expect(courseError('S' + '#'.repeat(38) + 'G')).toMatch(/path/);
  expect(parseFile(gameFile(example)).game).toEqual(example);
  for (const bad of ['no', '{}', 'x'.repeat(1048577), gameFile({ ...example, actions: ['A', 'A'] }),
    gameFile({ ...example, name: '<script>' }), gameFile({ ...example, states: [{ name: 'A', moves: [[9,0,'play'],[0,1,'win']] }] })])
    expect(() => parseFile(bad)).toThrow();
  const cp = practice(example).saved;
  for (const values of [[...cp.values, ...cp.values], [['Courtyard',[Infinity,1]]], [['Invalid',[1,2]]], [['Courtyard',[1]]]])
    expect(() => parseFile(JSON.stringify({...cp, values, format:'forge-agent-1'}))).toThrow();
});

test('controller agrees with greedy action selection for all four game types', async () => {
  for (const g of [{kind:'sky'}, {kind:'road'}, starter, example] satisfies Game[]) {
    const cp = practice(g, 'q', 200).saved;
    const url = 'data:text/javascript;base64,' + Buffer.from(controller(cp)).toString('base64');
    const policy = await import(/* @vite-ignore */ url);
    for (const [key, values] of cp.values) {
      expect(policy.knows(key)).toBe(true);
      expect(policy.act(key)).toBe(actions(g)[greedy(values)]);
    }
    expect(policy.knows('missing')).toBe(false);
    expect(policy.act('missing')).toBe(actions(g)[0]);
  }
});
