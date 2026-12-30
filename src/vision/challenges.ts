export const library = {
  flight: ['Stratos', 'Fly through the rings. Lift counters gravity.', 'Dive','Lift'],
  jump: ['Foundry', 'Time a jump over each incoming barrier.', 'Run', 'Jump'],
  park: ['Dock 09', 'Steer into the bay as the vehicle brakes. Straighten before stopping.', 'Left','Right'],
  goal: ['Last Line', 'Move the goalkeeper to intercept shots.', 'Left','Right'],
  evade: ['Debris', 'Dodge the falling mines. Stay outside their blast radius.', 'Left','Right'],
  depth: ['Vector Run', 'Steer through the openings in the approaching walls.', 'Left','Right'],
};
export type Kind=keyof typeof library;
export type Table=Record<string,number[]>;
export const kinds=Object.keys(library) as Kind[];
const clamp=(v:number,lo:number,hi:number)=>Math.max(lo,Math.min(hi,v));
function next(s:{seed:number}){
  s.seed=(Math.imul(s.seed,1664525)+1013904223)>>>0;
  return s.seed/4294967296;
}
export function start(kind:Kind,seed:number) {
  const s={kind,seed:Math.imul(seed+1,2654435761)>>>0,p:50,v:0,target:50,from:50,t:0,score:0,done:false,win:false,a:0};
  if(kind==='jump')s.p=0;
  spawn(s);
  return s;
}
export type Sim=ReturnType<typeof start>;
export function period(kind:Kind){
  return kind==='park'?26:kind==='jump'?14:kind==='goal'?10:12;
}
function spawn(s:Sim) {
  s.from=15+next(s)*70;
  s.target=15+next(s)*70;
  if(s.kind==='jump')s.target=8+Math.floor(next(s)*5);
  if(s.kind==='evade')s.target=clamp(s.p+(next(s)-.5)*50,14,86);
}
const remaining=(s:Sim)=>period(s.kind)-s.t%period(s.kind);
export function observation(s:Sim) {
  if(s.kind==='jump')return [s.target-s.t%14,Math.sign(s.v),Number(s.p>0)].join(',');
  if(s.kind==='evade')return [clamp(Math.round((s.target-s.p)/6),-5,5),s.p<27?-1:s.p>73?1:0,Number(remaining(s)<=3)].join(',');
  return [clamp(Math.round((s.target-s.p)/7),-5,5),Math.round(s.v/2),Number(remaining(s)<=3)].join(',');
}
export function step(s:Sim,a:number) {
  if(s.done)return 0;
  const kind=s.kind, end=remaining(s)===1;
  const gap=Math.abs(s.p-s.target);
  s.a=a;
  let reward=0;
  if(kind==='jump') {
    if(s.p===0 && a>0)s.v=9;
    s.p=Math.max(0,s.p+s.v);
    s.v=s.p===0?0:s.v-2;
    const obstacle=s.target-s.t%14;
    if(obstacle===0) {
      if(s.p<12){s.done=true;return -9;}
      reward=6;s.score++;
    } else reward=s.p>0 && obstacle>5 ? -.25 : .03;
  } else {
    if(kind==='flight')s.v=clamp(s.v*.65+3*a-.8,-6,6);
    else if(kind==='park')s.v=clamp(s.v*.6+a*2.7,-5,5);
    else s.v=a*(kind==='goal'?9:6);
    s.p=clamp(s.p+s.v,4,96);
    const distance=Math.abs(s.target-s.p);
    if(kind==='evade')reward=(Math.min(distance,26)-Math.min(gap,26))*.13;
    else reward=(gap-distance)*.12-Math.min(distance,60)*.008;
    if(kind==='park')reward-=Math.abs(s.v)*.06;
    if(end) {
      const ok=kind==='evade'?distance>17:kind==='park'?distance<8&&Math.abs(s.v)<2:distance<=12;
      if(!ok){s.done=true;return reward-6;}
      s.score++;reward+=5;
    }
  }
  s.t++;
  s.win=kind==='park'?s.score===1:s.score>=10;
  s.done=s.win;
  if(end&&!s.done)spawn(s);
  return reward;
}
export function action(q:Table,s:Sim) {
  const row=q[observation(s)];
  if(!row||row[1]>=Math.max(row[0],row[2]))return 0;
  return row[0]>row[2]?-1:1;
}
export function train(kind:Kind,episodes:number,q:Table={},offset=0){
  const rng={seed:123+offset};
  for(let i=0;i<episodes;i++){
    const s=start(kind,i+offset);
    while(!s.done) {
      const k=observation(s);
      const a=next(rng)<.4*(1-i/episodes)+.04?Math.floor(next(rng)*3)-1:action(q,s);
      const r=step(s,a),row=q[k]??(q[k]=[0,0,0]);
      const future=s.done?0:Math.max(...(q[observation(s)]??[0]));
      row[a+1]+=.24*(r+.91*future-row[a+1]);
    }
  }
  return q;
}
export function testPolicy(kind:Kind,table:Table) {
  let wins=0,score=0;
  for(let i=0;i<32;i++) {
    const s=start(kind,i+100000);
    while(!s.done)step(s,action(table,s));
    score+=s.score;wins+=Number(s.win);
  }
  return {wins,mean:score/32};
}
