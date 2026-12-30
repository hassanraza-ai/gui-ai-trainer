import { useEffect, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Bot, CirclePlay, Download, Gamepad2, Pause, RotateCcw, ScanEye, Upload, Zap } from 'lucide-react';
import { Modal } from '../../App';
import { download } from '../../data/download';
import { evaluate, readBrain, saveBrain, spawn, bearing, target, type Move, type Sport } from './engine';
import { renderer } from './render';
import { Session, type Mode } from './session';
import Connect from './Connect';
import starters from '../../vision/starters.json';
import './live.css';

const titles={ circuit:'Apex Circuit', reactor:'Reactor' };
const modes={ idle:'Ready', human:'You have control', watch:'AI playing', learn:'AI learning', practice:'Training' };
function Cover({game}:{game:Sport}) {
  const canvas=useRef<HTMLCanvasElement>(null);
  useEffect(()=>{renderer(canvas.current!,game)(spawn(game,0),false);},[game]);
  return <canvas width="800" height="450" aria-hidden="true" ref={canvas}/>;
}

export default function Live({close,classic,vision}:{close:()=>void;classic:()=>void;vision:()=>void}) {
  const [games,setGames]=useState(()=>({circuit:new Session('circuit'),reactor:new Session('reactor')}));
  const [choice,select]=useState<Sport|'connect'>('circuit');
  const [lite,setLite]=useState(()=>matchMedia('(max-width: 680px)').matches || (navigator.hardwareConcurrency||2)<=4);
  const [erase,setErase]=useState(false);
  const [error,setError]=useState('');
  const [,redraw]=useState(0);
  const refresh=()=>redraw(x=>x+1);
  const game=choice==='connect'?'circuit':choice;
  const s=games[game],m=s.match;
  const field=useRef<HTMLCanvasElement>(null);
  const input=useRef<HTMLInputElement>(null);
  const car=game==='circuit';
  const busy=s.mode==='practice';
  function take(mode:Mode) {
    setErase(false);
    s.take(mode);
    refresh();
  }
  function choose(next:typeof choice) {
    if(next===choice)return;
    if(choice!=='connect' && s.mode!=='idle') {s.paused=true;s.human=0;}
    setErase(false);
    setError('');
    select(next);
  }
  function pause() {
    if(m.done && s.mode==='human'){s.restart();s.paused=false;}
    else s.paused=!s.paused;
    s.human=0;
    refresh();
  }

  useEffect(()=>{
    if(!field.current || choice==='connect')return;
    const paint=renderer(field.current,choice);
    let id=0, last=performance.now(), stamp=0, debt=0, end=0, rendered=0;
    let old={...s.match};
    function frame(time:number) {
      const elapsed=Math.min(120,time-last);
      last=time;
      if(s.mode==='practice' && !s.paused) {
        const until=performance.now()+(lite?3:8);
        for(let i=0;i<(lite?1:3) && performance.now()<until;i++)s.batch();
        debt=0;
      } else if(!s.paused && s.mode!=='idle') {
        if(s.match.done) {
          if(!end) end=time;
          if(time-end>Math.max(200,900/s.speed)) {s.restart();end=0;debt=0;}
        } else {
          end=0;
          debt+=elapsed*(s.mode==='human'?1:s.speed);
          while(debt>=1000/15 && !s.match.done) {
            old={...s.match};
            s.tick();if(s.paused)refresh();debt-=1000/15;
          }
        }
      }
      if(time-rendered>=(lite?32:14) && (!s.paused && s.mode!=='idle' || time-stamp>=100)) {
        const a=s.match;
        const t=a.done || a.ticks===0 || s.paused || old.round!==a.round ? 1 : Math.min(1,debt*15/1000);
        paint({...a,x:old.x+(a.x-old.x)*t,y:old.y+(a.y-old.y)*t,pad:old.pad+(a.pad-old.pad)*t,
          angle:old.angle+(a.angle-old.angle)*t},s.sensors);
        rendered=time;
      }
      if(time-stamp>=100) {stamp=time;if(!s.paused && s.mode!=='idle')refresh();}
      id=requestAnimationFrame(frame);
    }
    paint(s.match,s.sensors);
    id=requestAnimationFrame(frame);
    const hide=()=>{s.human=0;if(document.hidden && s.mode!=='idle') {s.paused=true;refresh();}};
    const release=()=>{s.human=0;};
    function key(e:KeyboardEvent) {
      if(e.metaKey || e.ctrlKey || e.altKey || e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement)return;
      const a=['ArrowLeft','KeyA'].includes(e.code)?-1:['ArrowRight','KeyD'].includes(e.code)?1:0;
      if(!a)return;
      e.preventDefault();
      if(e.type==='keyup') {if(s.human===a)s.human=0;return;}
      if(s.mode==='idle' || s.mode==='human' && s.match.done) s.take('human');
      if(s.mode==='human')s.human=a;
    }
    document.addEventListener('visibilitychange',hide);
    window.addEventListener('keydown',key);window.addEventListener('keyup',key);window.addEventListener('blur',release);
    return ()=>{
      cancelAnimationFrame(id);document.removeEventListener('visibilitychange',hide);
      window.removeEventListener('keydown',key);window.removeEventListener('keyup',key);window.removeEventListener('blur',release);
    };
  },[s,choice,lite]);

  function direction(a:Move) {
    const left=a===-1;
    return <button className="button live-key" aria-label={left?'Hold left':'Hold right'} data-on={m.last===a}
      onPointerDown={e=>{
        e.preventDefault();e.currentTarget.setPointerCapture(e.pointerId);
        if(s.mode!=='human'||s.match.done||s.paused)take('human');
        s.human=a;
      }} onLostPointerCapture={()=>{if(s.human===a)s.human=0;}}
      onClick={e=>{if(e.detail===0){take('human');s.human=a;s.tick();s.human=0;}}}>
      {left?<ArrowLeft size={20}/>:<ArrowRight size={20}/>}{left?'Left':'Right'}
    </button>;
  }
  const scores=s.scores, top=Math.max(1,...scores);
  const feedback=car?'Steering':'Paddle';
  const action=m.last<0?'Left':m.last>0?'Right':car?'Straight':'Hold';
  const one=car? Math.round(bearing(m)*180/Math.PI)+'°':Math.round(target(m)-m.pad)+' px';
  const two=car?Math.round(m.offset)+' px':m.vy<0?'Up':'Down';
  return <Modal title="Game Lab" close={close}>
    <div className="live">
      <div className="live-row"><b>Live library · Forge 3.0</b><button className="button small" onClick={vision}>Vision Trainer &amp; more games</button></div>
      <div className="live-library">
        {(['circuit','reactor'] as const).map(g=><button key={g} data-initial-focus={g==='circuit'?'true':undefined} aria-pressed={choice===g} aria-label={titles[g]} onClick={()=>choose(g)}>
          <Cover game={g}/><span><b>{titles[g]}</b><small>{g==='circuit'?'Time trial':'Brick arena'}</small></span></button>)}
        <button aria-pressed={choice==='connect'} onClick={()=>choose('connect')}><Gamepad2 size={24}/><span><b>My game</b><small>HTML canvas</small></span></button>
        <button onClick={classic}><span><b>Step lab</b><small>Courses &amp; rules</small></span></button>
      </div>
      {choice==='connect'?<Connect/>:<>
      <div className="live-layout">
        <div className="live-play">
          <div className="live-row">
            <h3>{titles[game]}</h3>
            <span className="live-mode" role="status">{s.paused?(m.done&&s.mode==='human'?'Run ended':'Paused'):modes[s.mode]}</span>
          </div>
          <div className="live-screen">
            <canvas width="800" height="450" ref={field} role="img" aria-label={car?'Race car on a two-lap circuit':'Paddle and ball in the brick arena'}/>
            {busy && <div className="live-shade"><strong>Practicing · {60-s.remaining} / 60</strong><progress max={60} value={60-s.remaining}/></div>}
            {s.paused && !busy && <button className="live-shade" onClick={pause}><CirclePlay size={38}/>{m.done&&s.mode==='human'?'Try again':'Resume'}</button>}
          </div>
          <div className="live-row live-controls">
            {direction(-1)}
            <div><b>{feedback} · {action}</b><small>{car?'Automatic throttle':'Automatic serve'}</small></div>
            {direction(1)}
          </div>
          <div className="live-row">
            <button className="button small" disabled={s.mode==='idle'} onClick={pause}>{s.paused?<CirclePlay size={15}/>:<Pause size={15}/>}
              {s.paused?'Resume':'Pause'}</button>
            <button className="button small" disabled={busy} onClick={()=>{s.restart();s.paused=false;refresh();}}><RotateCcw size={15}/>Restart</button>
            <button className="button small" aria-pressed={s.sensors} onClick={()=>{s.sensors=!s.sensors;refresh();}}><ScanEye size={15}/>Sensors</button>
            <button className="button small" disabled={s.mode==='human'||busy} aria-label="AI speed" onClick={()=>{s.speed=s.speed===1?4:s.speed===4?12:1;refresh();}}>{s.speed}×</button>
          </div>
          <p>{car?'Finish two laps without leaving the road. The green marker is the next target.':'Clear all 60 blocks. Aim with the edge of your paddle to change the bounce.'} Hold ← / → or A / D to steer. On touch, hold Left or Right.</p>
          <div className="live-stats">
            <div>{car?'Segments':'Points'}<b>{m.score}</b></div><div>Reward<b>{s.reward.toFixed(2)}</b></div>
            <div>{car?'Turn':'Aim gap'}<b>{one}</b></div><div>{car?'Offset':'Ball'}<b>{two}</b></div>
          </div>
        </div>
        <div className="live-panel">
          <h3>Who plays?</h3>
          <div className="live-pair">
            <button className="button" aria-pressed={s.mode==='human'} onClick={()=>take('human')}><Gamepad2 size={17}/>Play myself</button>
            <button className="button" aria-pressed={s.mode==='watch'} onClick={()=>take('watch')}><Bot size={17}/>AI plays</button>
          </div>
          <label><input type="checkbox" checked={s.teach} onChange={e=>{s.teach=e.target.checked;refresh();}}/> Learn from my moves</label>
          <small>{s.samples} demonstrations · {s.brain.size} situations learned</small>
          <div className="live-row"><b>Train the AI</b>
            <select aria-label="Live algorithm" disabled={busy} value={s.method} onChange={e=>{s.method=e.target.value==='q'?'q':'sarsa';refresh();}}>
              <option value="q">Q-learning</option><option value="sarsa">SARSA</option>
            </select>
          </div>
          <button className="button primary" onClick={()=>take('learn')} aria-pressed={s.mode==='learn'}><CirclePlay size={18}/>Watch AI learn</button>
          <button className="button" disabled={busy} onClick={()=>take('practice')}><Zap size={16}/>Train 60 runs</button>
          <p>Watch the AI try moves and retry after each run. Train 60 runs speeds through practice, then lets you watch the trained AI play.</p>
          <div className="live-row"><strong>{s.rounds} practice runs</strong><small>Best {s.best}</small></div>
          <div className="live-bars" aria-label="Recent practice scores">
            {scores.length===0?<small>Scores appear here as the AI learns.</small>:scores.map((v,i)=>
              <i key={i} title={'Score '+v} style={{height:Math.max(3,v/top*100)+'%'}}/>)}
          </div>
          <div className="live-row">
            <button className="button small" disabled={busy} onClick={()=>{s.evaluation=evaluate(game,s.brain);refresh();}}>Test agent</button>
            <span>Before {s.baseline.toFixed(1)} · Now {s.evaluation?.toFixed(1)??'—'}</span>
          </div>
          <small>Mean {car?'segments':'points'} on 8 fixed starts. The untrained agent gives no input.</small>
        </div>
      </div>
      {error && <p role="alert">{error}</p>}
      <div className="live-row live-files">
        <div className="row-actions">
          <button className="button small" disabled={busy||!!s.brain.size} onClick={()=>{
            const next=new Session(game);
            Object.assign(next,readBrain(JSON.stringify(starters.live[game]),game));
            next.evaluation=evaluate(game,next.brain);
            next.take('watch');setGames({...games,[game]:next});
          }}>Play trained starter</button>
          <button className="button small" disabled={busy||!s.brain.size} onClick={()=>download(saveBrain(game,s.brain,s.rounds,s.method),game+'.live.json','application/json')}><Download size={15}/>Save AI</button>
          <input hidden disabled={busy} type="file" accept=".json" aria-label="Live agent file" ref={input} onChange={async e=>{
            const file=e.target.files?.[0];e.target.value='';if(!file)return;
            try {
              if(file.size>65536)throw Error('Choose a live agent under 64 KiB.');
              const next=new Session(game);
              Object.assign(next,readBrain(await file.text(),game));
              next.evaluation=evaluate(game,next.brain);
              setGames(old=>({...old,[game]:next}));setError('');
            }catch{setError('Choose a valid '+titles[game]+' agent saved by Game Lab.');}
          }}/>
          <button className="button small" disabled={busy} onClick={()=>input.current?.click()}><Upload size={15}/>Load AI</button>
          {erase?<><button className="button small danger" onClick={()=>{setGames({...games,[game]:new Session(game)});setErase(false);}}>Confirm reset</button>
            <button className="button small" onClick={()=>setErase(false)}>Keep AI</button></>:
            <button className="button small" disabled={busy} onClick={()=>setErase(true)}>Reset AI</button>}
        </div>
        <label><input type="checkbox" checked={lite} onChange={e=>setLite(e.target.checked)}/> Lite rendering</label>
      </div>
      <small>Save your AI before closing, opening Vision Trainer or switching to Step lab. Switching live games keeps both agents in this session.</small>
      </>}
    </div>
  </Modal>;
}
