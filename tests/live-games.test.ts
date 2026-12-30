import { expect, test } from 'vitest';
import { readBrain, saveBrain, state } from '../src/games/live/engine';
import { Session } from '../src/games/live/session';

for (const game of ['circuit','reactor'] as const) {
  for (const method of ['q','sarsa'] as const) {
    test(game+' improves after 60 practice runs using '+method, () => {
      const s=new Session(game);
      s.method=method;
      s.take('practice');
      for(let i=0;i<60;i++)s.batch();
      expect(s.remaining).toBe(0);
      expect(s.rounds).toBe(60);
      expect(s.mode).toBe('watch');
      expect(s.evaluation).toBeGreaterThan(s.baseline);
      expect(s.evaluation).toBeGreaterThanOrEqual(300);
      const copy=readBrain(saveBrain(game,s.brain,s.rounds,s.method),game);
      expect(copy.brain).toEqual(s.brain);
      const before=saveBrain(game,s.brain,s.rounds,s.method);
      s.tick();
      expect(s.match.ticks).toBe(3);
      expect(saveBrain(game,s.brain,s.rounds,s.method)).toBe(before);
    });
  }
}

test('human demonstration, takeover, pause and visible online learning use the same run',()=>{
  const s=new Session('circuit');
  const key=state(s.match);
  s.take('human');s.human=-1;s.tick();
  expect(s.brain.get(key)![0]).toBeGreaterThan(0);
  s.take('learn');
  expect(s.match.ticks).toBe(3);
  s.paused=true;s.tick();
  expect(s.match.ticks).toBe(3);
  s.paused=false;s.tick();
  expect(s.match.ticks).toBe(6);
  s.take('watch');
  expect(s.match.ticks).toBe(6);
  s.take('practice');s.paused=true;s.batch();
  expect(s.remaining).toBe(60);
});

test('reject another game or damaged weights',()=>{
  const brain=saveBrain('reactor',new Map([['0,1',[0,1,2]]]),15,'q');
  expect(()=>readBrain(brain,'circuit')).toThrow();
  expect(()=>readBrain(brain.replace('[0,1,2]','[0,null,2]'),'reactor')).toThrow();
});
