import { z } from 'zod';

export const roles = {
  field: 'Play area', bar: 'Health or progress', score: 'Numeric score', player: 'Player color',
  goal: 'Finish marker', end: 'Game over', restart: 'Restart button',
};
export const methods = { auto: 'Auto', q: 'Q-learning', imitate: 'Imitation', evolution: 'Neuroevolution',
  dqn: 'DQN', ppo: 'PPO', sac: 'SAC · steering' };
export const keys = { arrows: 'Four arrows', wasd: 'WASD', steer: 'Left / right', jump: 'Space', drive: 'Left / right / space' };
export const profiles = { lite: 'Lite · 84² · CPU', balanced: 'Balanced · 128²', performance: 'Performance · 192²' };
const unit = z.number().min(0).max(1);
const rgb = z.number().int().min(0).max(255);
export const region = z.object({
  role: z.enum(['field','bar','score','player','goal','end','restart']),
  x:unit,y:unit,w:unit,h:unit,color:z.tuple([rgb,rgb,rgb]),weight:z.number().min(-10).max(10),threshold:unit,
}).strict().refine(r=>r.w>=.01 && r.h>=.01 && r.x+r.w<=1.00001 && r.y+r.h<=1.00001);
export const config = z.object({
  format:z.literal('forge-vision-1'), profile:z.enum(['lite','balanced','performance']),
  layout:z.enum(['arrows','wasd','steer','jump','drive']), method:z.enum(['auto','q','imitate','evolution','dqn','ppo','sac']),
  restart:z.boolean(),gpu:z.boolean(),regions:z.array(region).max(7),
}).strict().refine(c=>new Set(c.regions.map(r=>r.role)).size===c.regions.length);
export type Setup=z.infer<typeof config>;
export type Region=z.infer<typeof region>;
export type Role=Region['role'];
export const initial:Setup={format:'forge-vision-1',profile:'lite',layout:'steer',method:'auto',restart:false,gpu:false,regions:[]};
export function rectangle(x:number,y:number,x2:number,y2:number) {
  return {x:Math.min(x,x2),y:Math.min(y,y2),w:Math.abs(x-x2),h:Math.abs(y-y2)};
}
export function check(s:Setup) {
  if(s.method==='sac' && s.layout!=='steer')return 'Choose Left / right for continuous SAC steering.';
  if(s.restart && !['end','restart'].every(k=>s.regions.some(r=>r.role===k)))return 'Draw Game over and Restart button regions before enabling restart.';
  return '';
}
export function coverage(data:Uint8ClampedArray, color:Region['color']) {
  let n=0;
  for(let i=0;i<data.length;i+=4) if(Math.max(...color.map((v,j)=>Math.abs(data[i+j]-v)))<=42)n++;
  return n/Math.max(1,data.length/4);
}
