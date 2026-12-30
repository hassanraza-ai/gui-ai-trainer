import {kinds,train} from '../src/vision/challenges';
import {practice,saveBrain,type Brain} from '../src/games/live/engine';
import {writeFileSync} from 'node:fs';
const lessons=Object.fromEntries(kinds.map(k=>[k,train(k,900)]));
const live=Object.fromEntries((['circuit','reactor'] as const).map(k=>{
  const table:Brain=new Map();
  for(let i=0;i<60;i++)practice(k,'q',table,i);
  return [k,JSON.parse(saveBrain(k,table,60,'q'))];
}));
writeFileSync('src/vision/starters.json',JSON.stringify({lessons,live})+'\n');
