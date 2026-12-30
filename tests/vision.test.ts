import {expect,test} from 'vitest';
import {train,testPolicy,kinds,action,start,step} from '../src/vision/challenges';
import {config,initial,rectangle,check,coverage} from '../src/vision/schema';
import starters from '../src/vision/starters.json';
import {practice,readBrain,type Brain} from '../src/games/live/engine';

for(const kind of kinds){
  test(kind+' has a reproducible starter that improves over neutral on fresh starts',()=>{
    const policy=starters.lessons[kind];
    expect(train(kind,900)).toEqual(policy);
    const result=testPolicy(kind,policy),before=testPolicy(kind,{});
    expect(result.wins).toBeGreaterThan(before.wins);
    expect(result.mean).toBeGreaterThan(before.mean);
    const s=start(kind,22);
    for(let i=0;i<200&&!s.done;i++)step(s,action(policy,s));
    expect(s.done).toBe(true);
    const done={...s};
    expect(step(s,1)).toBe(0);
    expect(s).toEqual(done);
  });
}
test('the live starters match the CPU simulator',()=>{
  for(const sport of ['circuit','reactor'] as const){
    const a:Brain=new Map();
    for(let i=0;i<60;i++)practice(sport,'q',a,i);
    expect(readBrain(JSON.stringify(starters.live[sport]),sport).brain).toEqual(a);
  }
});
test('normalized vision setup rejects invalid shapes and unsafe restarts',()=>{
  const rect=rectangle(.75,.75,.25,.25);
  expect(rect).toEqual({x:.25,y:.25,w:.5,h:.5});
  const r={role:'bar',...rect,threshold:.6,weight:1,color:[2,3,4]};
  const valid=config.parse({...initial,regions:[r]});
  expect(check(valid)).toBe('');
  expect(coverage(new Uint8ClampedArray([0,0,0,255,255,255,255,255]),valid.regions[0].color)).toBe(.5);
  expect(config.safeParse({...initial,regions:[r,r]}).success).toBe(false);
  expect(config.safeParse({...initial,regions:[{...r,w:.9}]}).success).toBe(false);
  expect(config.safeParse({...initial,command:'never'}).success).toBe(false);
  expect(check({...initial,restart:true})).toContain('Restart');
  expect(check({...initial,method:'sac',layout:'jump'})).toContain('Left');
});
