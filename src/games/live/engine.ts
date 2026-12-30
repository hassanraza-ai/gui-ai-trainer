// One decision spans three physics ticks. The renderer and practice batches share this implementation.
export type Sport = 'circuit' | 'reactor';
export type Method = 'q' | 'sarsa';
export type Move = -1 | 0 | 1;
export type Point = { x: number; y: number };
export const count = 160;
export const radius = 33;
export const track: Point[] = Array.from({length:count}, (_,i) => {
  const t = i * 2 * Math.PI / count;
  return { x: 400 + 292*Math.cos(t) + 39*Math.sin(3*t),
    y: 207 + 150*Math.sin(t) - 32*Math.cos(2*t) + 14*Math.sin(4*t) };
});
export const node = (i: number) => track[(i+count*4)%count];
export function heading(i: number) {
  const a = node(i-1), b = node(i+1);
  return Math.atan2(b.y-a.y,b.x-a.x);
}
const clip = (v:number,a:number,b:number) => Math.max(a,Math.min(v,b));
export const brick = (i:number) => ({ x: 86.5 + i%12*57, y: 59+Math.floor(i/12)*26 });
export function spawn(game: Sport, round: number) {
  const car = game === 'circuit';
  const start = round%5===0 ? 0 : round*37%count;
  const angle = heading(start);
  const vx = ((round*71)%113/113-.5)*6.4;
  return {
    game, round, x: car ? node(start).x : 400, y: car ? node(start).y : 278, angle,
    vx: car ? 0 : Math.abs(vx)<1.2 ? 1.7 : vx, vy: -4.8, pad: 400,
    index:start, offset:0, progress:0, ticks:0, hits:0, score:0, done:false, won:false,
    tiles: car ? [] : Array.from({length:60},(_,i)=> (i%12 === 0 || i%12===11) && i<24 ? 2 : 1),
    streak:0, last:0 as Move,
  };
}
export type Match = ReturnType<typeof spawn>;
export function bearing(m:Match) {
  const next = node(m.index+5);
  const delta = Math.atan2(next.y-m.y,next.x-m.x) - m.angle;
  return Math.atan2(Math.sin(delta),Math.cos(delta));
}
export function target(m: Match) {
  const x = m.x + m.vx * ((m.vy > 0 ? 391-m.y : 0)/Math.abs(m.vy));
  const u = ((x-46)%1416+1416)%1416;
  return 46 + (u>708 ? 1416-u : u);
}
export function state(m:Match) {
  return m.game==='circuit'
    ? [clip(Math.round(bearing(m)*6),-6,6),Math.round(m.offset/14)].join(',')
    : [clip(Math.round((target(m)-m.pad)/36),-6,6),Math.sign(m.vy)].join(',');
}

function drive(m:Match,a:Move) {
  m.angle+=a*0.097;
  m.x+=Math.cos(m.angle)*2.65;
  m.y+=Math.sin(m.angle)*2.65;
  let closest = Infinity, change = 0;
  for (let d=-3; d<=3; d++) {
    const p=node(m.index+d);
    const dist=(p.x-m.x)**2+(p.y-m.y)**2;
    if (dist<closest) { change=d; closest=dist; }
  }
  m.progress+=change;
  m.index=(m.index+count+change)%count;
  const mid=node(m.index), h=heading(m.index);
  m.offset=(m.y-mid.y)*Math.cos(h)-(m.x-mid.x)*Math.sin(h);
  m.score=Math.max(0,m.progress);
  m.won=m.progress>=2*count;
  m.done=m.won || closest>(radius-6)**2 || m.progress < -6 || m.ticks>=1500;
  return m.won ? 15 : m.done ? -10 :
    0.4*change + 0.23 - Math.min(1,Math.abs(bearing(m)))*0.75 - Math.abs(m.offset)*0.012;
}

function deflect(m:Match,a:Move) {
  m.pad=clip(m.pad+6.8*a,92,708);
  m.x+=m.vx;
  m.y+=m.vy;
  let reward=0;
  if(m.x<=46 || m.x>=754) { m.vx*=-1; m.x=clip(m.x,46,754); }
  if(m.y<=37) { m.vy=Math.abs(m.vy); m.y=37; }
  for (let i=0; i<60 && m.y<205; i++) {
    if(!m.tiles[i]) continue;
    const b=brick(i), dx=Math.abs(m.x-b.x),dy=Math.abs(m.y-b.y);
    if(dx>33 || dy>17) continue;
    if(33-dx < 17-dy) { m.vx*=-1; m.x=b.x+Math.sign(m.x-b.x)*33; }
    else { m.vy*=-1; m.y=b.y+Math.sign(m.y-b.y)*17; }
    m.tiles[i]--;
    m.streak++;
    m.score+=10*Math.min(5,m.streak);
    m.won=!m.tiles.some(Boolean);
    reward+=.5;
    break;
  }
  if(m.vy>0 && m.y>=391 && m.y-m.vy<391 && Math.abs(m.x-m.pad)<=59) {
    m.vx=clip((m.x-m.pad)*0.077 + a*0.55,-4.5,4.5);
    m.vy=-Math.sqrt(32-m.vx*m.vx);
    m.hits++;
    m.streak=0;
    reward+=2;
  }
  m.done=m.y>434 || m.won || m.ticks>=5400;
  return reward+(m.y>434?-9:0);
}

export function advance(m:Match,a:Move) {
  if(m.done) return 0;
  m.last=a;
  const aim = m.game==='reactor' ? target(m) : 0;
  const distance = Math.abs(aim-m.pad);
  let reward=0;
  for(let i=0;i<3 && !m.done;i++) {
    m.ticks++;
    reward+=m.game==='circuit'?drive(m,a):deflect(m,a);
  }
  if(m.game==='reactor') {
    const change=distance-Math.abs(aim-m.pad);
    reward+=clip(change/12,-1.5,1.5)+(Math.abs(aim-m.pad)<18 ? 1 : 0);
  }
  return reward;
}

type Row = [number,number,number];
export type Brain = Map<string,Row>;
export function decide(brain:Brain, key:string, explore:number, random:()=>number): Move {
  if (explore>0 && random()<explore) return (Math.floor(random()*3)-1) as Move;
  const row=brain.get(key);
  if (!row || (row[1]>=row[0] && row[1]>=row[2])) return 0;
  return row[0]>row[2] ? -1 : 1;
}

export function coach(brain:Brain,key:string,a:Move) {
  const row:Row=brain.get(key)??[0,0,0];
  row[a+1]=Math.max(...row)+0.8;
  for (let i=0;i<3;i++) row[i]=Math.max(-12,row[i]-0.5);
  if(row[a+1]>16) for(let i=0;i<3;i++) row[i]-=2;
  brain.set(key,row);
}

export function learn(brain:Brain,method:Method,key:string,a:Move,reward:number,m:Match,next:Move) {
  const row:Row=brain.get(key)??[0,0,0];
  const future=brain.get(state(m));
  const value=m.done || !future ? 0 : method==='q' ? Math.max(...future) : future[next+1];
  row[a+1]+=.16*(reward+(m.game==='reactor' ? .65 : .92)*value-row[a+1]);
  brain.set(key,row);
}

export function practice(game:Sport,method:Method,brain:Brain,round:number) {
  const m=spawn(game,round);
  let x=(round+1)*7919;
  const rng=()=>{ x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296; };
  const epsilon=.04+.32*Math.exp(-round/75);
  let a=decide(brain,state(m),epsilon,rng);
  while(!m.done) {
    const key=state(m), reward=advance(m,a);
    const next=decide(brain,state(m),epsilon,rng);
    learn(brain,method,key,a,reward,m,next);
    a=next;
  }
  return m.score;
}

export function evaluate(game:Sport, brain:Brain, n=8) {
  let total=0;
  for(let i=0;i<n;i++) {
    const m=spawn(game,10000+i);
    while(!m.done) advance(m,decide(brain,state(m),0,Math.random));
    total+=m.score;
  }
  return total/n;
}

export function saveBrain(game:Sport,brain:Brain,rounds:number,method:Method) {
  return JSON.stringify({format:'forge-live-1',game,method,rounds,rows:[...brain]});
}
export function readBrain(json:string,game:Sport) {
  if(json.length>65536) throw Error('Choose an agent smaller than 64 KiB.');
  const data=JSON.parse(json);
  if(!data || data.format!=='forge-live-1' || data.game!==game || !['q','sarsa'].includes(data.method)
    || !Number.isSafeInteger(data.rounds) || data.rounds<0 || data.rounds>1e9 || !Array.isArray(data.rows) || data.rows.length>128)
    throw Error('Open a live agent saved for this game.');
  const brain:Brain=new Map();
  for (const row of data.rows) {
    if(!Array.isArray(row)||row.length!==2||typeof row[0]!=='string'||!/^(-?[0-6]),(-?[0-2])$/.test(row[0])||
      brain.has(row[0])||!Array.isArray(row[1])||row[1].length!==3||!row[1].every((v:unknown)=>typeof v==='number'&&Number.isFinite(v)&&Math.abs(v)<10000))
      throw Error('Invalid agent data.');
    brain.set(row[0],row[1] as Row);
  }
  return {brain, rounds:data.rounds as number,method:data.method as Method};
}
