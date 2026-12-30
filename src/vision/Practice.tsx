import {useEffect, useRef, useState} from 'react';
import { action, kinds, library, observation, start, step, testPolicy, train, type Kind, type Table } from './challenges';
import {paint} from './paint';
import starters from './starters.json';

function Cover({kind}:{kind:Kind}) {
  const ref=useRef<HTMLCanvasElement>(null);
  useEffect(()=>{paint(ref.current!.getContext('2d')!,start(kind,42),false);},[kind]);
  return <canvas width="700" height="380" ref={ref} aria-hidden="true"/>;
}

export default function Practice(){
  const [kind,choose]=useState<Kind>('flight');
  return <div className="v-columns">
    <section>
      <h3>Six simulation challenges</h3>
      <div className="v-games">{kinds.map(k=><button key={k} aria-pressed={kind===k} onClick={()=>choose(k)}>
        <Cover kind={k}/>{library[k][0]}</button>)}</div>
      <Exercise key={kind} kind={kind}/>
    </section>
    <section className="v-card">
      <h3>Practice on this device</h3>
      <p>Watch a starter trained for 900 episodes or train a fresh agent. Take over at any time with the arrow keys or touch buttons. These games use compact state observations and Q-learning.</p>
      <p>Use Racing &amp; Game Lab for Apex Circuit, Reactor and HTML games. For a desktop game, use Window setup.</p>
      <p>Each test uses the same 32 new starting conditions. A win means clearing ten encounters or parking inside the bay. Training results can change with the scenario.</p>
    </section>
  </div>;
}

function Exercise({kind}:{kind:Kind}){
  const canvas=useRef<HTMLCanvasElement>(null);
  const [table,setTable]=useState<Table>(starters.lessons[kind]);
  const [mode,control]=useState<'You'|'AI'>('AI');
  const [moving,run]=useState(false);
  const [sensors,toggle]=useState(true);
  const [trained,episodes]=useState(900);
  const [busy,setBusy]=useState(false);
  const [frame,display]=useState(()=>start(kind,42));
  const held=useRef(0);
  const [score,rate]=useState(()=>testPolicy(kind,table));
  const [before]=useState(()=>testPolicy(kind,{}));
  const [name,hint,left,right]=library[kind];
  const [turn,setTurn]=useState(42);
  function reset(){
    setTurn(turn+1);display(start(kind,turn+1));held.current=0;
  }
  function play(who:'You'|'AI'){
    if(frame.done)reset();
    control(who);run(true);
  }
  useEffect(()=>{
    paint(canvas.current!.getContext('2d')!,frame,sensors);
    if(!moving||frame.done)return;
    const id=setTimeout(()=>{
      const next={...frame};
      step(next,mode==='You'?held.current:action(table,next));
      display(next);if(next.done)run(false);
    },115);
    return ()=>clearTimeout(id);
  },[moving,mode,frame,table,sensors]);
  useEffect(()=>{
    function press(e:KeyboardEvent){
      if(!['ArrowLeft','ArrowRight'].includes(e.key)||busy)return;
      e.preventDefault();
      if(e.type==='keyup'){held.current=0;return;}
      if(!e.repeat){play('You');held.current=e.key==='ArrowLeft'?-1:1;}
    }
    function pause(){held.current=0;run(false);}
    window.addEventListener('keydown',press);window.addEventListener('keyup',press);
    window.addEventListener('blur',pause);document.addEventListener('visibilitychange',pause);
    return ()=>{
      window.removeEventListener('keydown',press);window.removeEventListener('keyup',press);
      window.removeEventListener('blur',pause);document.removeEventListener('visibilitychange',pause);
    };
  });
  const timer=useRef<number|undefined>(undefined);
  useEffect(()=>()=>clearTimeout(timer.current),[]);
  function fresh(){
    run(false);reset();setBusy(true);
    let count=0;
    const q:Table={};
    function more(){
      train(kind,20,q,count);
      count+=20;episodes(count);
      if(count<200)timer.current=window.setTimeout(more,20);
      else{setBusy(false);setTable(q);rate(testPolicy(kind,q));control('AI');run(true);}
    }
    more();
  }
  return <>
    <div className="v-row"><b>{name} · {frame.score} / {kind==='park'?1:10}</b>
      <span role="status">{busy?'Training':frame.win?'Won':frame.done?'Try again':moving?mode+' playing':'Paused'}</span></div>
    <canvas ref={canvas} width={700} height={380} aria-label={name+' simulation'} role="img"/>
    <div className="v-row">
      {[-1,1].map(a=><button key={a} className="button" disabled={busy} style={{touchAction:'none',minWidth:'22%'}}
        onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);play('You');held.current=a;}}
        onLostPointerCapture={()=>{held.current=0;}} onClick={e=>{if(e.detail===0&&!frame.done){
          const f={...frame};step(f,a);display(f);control('You');run(false);
        }}}>{a<0?'← '+left:right+' →'}</button>)}
      <span>{frame.a<0?left:frame.a>0?right:'Neutral'}</span>
    </div>
    <p>{hint} {sensors?'State '+observation(frame):''}</p>
    <div className="row-actions">
      <button className="button primary" disabled={busy} onClick={()=>play('AI')}>Watch agent</button>
      <button className="button" disabled={busy} onClick={()=>play('You')}>Take control</button>
      <button className="button" disabled={busy||frame.done} onClick={()=>run(!moving)}>{moving?'Pause':'Resume'}</button>
      <button className="button" disabled={busy} onClick={reset}>Restart</button>
      <button className="button" aria-pressed={sensors} onClick={()=>toggle(!sensors)}>Sensors</button>
    </div>
    <div className="row-actions"><button className="button" disabled={busy} onClick={fresh}>Train from scratch</button>
      <button className="button" disabled={busy} onClick={()=>{run(false);reset();setTable(starters.lessons[kind]);rate(testPolicy(kind,starters.lessons[kind]));episodes(900);}}>Restore starter</button>
      <span>{trained} episodes</span>
    </div>
    {!busy&&<p>Wins in 32 tests · No input {before.wins} · Agent {score.wins} · Average score {score.mean.toFixed(2)}</p>}
  </>;
}
