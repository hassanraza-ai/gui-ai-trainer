import { advance, coach, decide, evaluate, learn, practice, spawn, state, type Brain, type Method, type Move, type Sport } from './engine';

export type Mode = 'idle' | 'human' | 'learn' | 'watch' | 'practice';
export class Session {
  game:Sport;
  match:ReturnType<typeof spawn>;
  mode:Mode='idle';
  paused=false;
  method:Method='q';
  brain:Brain=new Map();
  best=0;
  rounds=0;
  races=0;
  samples=0;
  teach=true;
  sensors=true;
  speed=1;
  human:Move=0;
  pending?:Move;
  reward=0;
  scores:number[]=[];
  remaining=0;
  evaluation?:number;
  baseline:number;
  constructor(game:Sport) {
    this.game=game;
    this.match=spawn(game,0);
    this.baseline=evaluate(game,this.brain);
  }
  restart() {
    this.match=spawn(this.game,this.races);
    this.reward=0;
    this.pending=undefined;
    this.human=0;
  }
  take(mode:Mode) {
    if(this.match.done || mode==='practice' || this.mode==='practice') this.restart();
    this.human=0;
    this.pending=undefined;
    this.mode=mode;
    this.paused=false;
    this.remaining=mode==='practice'?60:0;
  }
  record(score:number) {
    this.scores=[...this.scores.slice(-39),score];
    this.best=Math.max(this.best,score);
    this.rounds++;
    this.evaluation=undefined;
  }
  batch() {
    if(this.paused || this.mode!=='practice')return;
    this.record(practice(this.game,this.method,this.brain,this.rounds));
    if(--this.remaining===0) {
      this.evaluation=evaluate(this.game,this.brain);
      this.take('watch');
    }
  }
  tick() {
    if(this.paused || this.mode==='practice'|| this.mode==='idle'||this.match.done) return;
    const m=this.match, key=state(m);
    const pick=()=>decide(this.brain,state(m),this.mode==='learn' ? .03+.32*Math.exp(-this.rounds/45) : 0,Math.random);
    const move=this.mode==='human' ? this.human : this.pending ?? pick();
    if(this.mode==='human' && this.teach) {
      coach(this.brain,key,move);
      this.samples++;
      this.evaluation=undefined;
    }
    this.reward=advance(m,move);
    if(this.mode==='learn') {
      const next=pick();
      learn(this.brain,this.method,key,move,this.reward,m,next);
      this.pending=next;
      this.evaluation=undefined;
    }
    if(m.done) {
      this.races++;
      if(this.mode==='learn')this.record(m.score);
      if(this.mode==='human')this.paused=true;
    }
  }
}
