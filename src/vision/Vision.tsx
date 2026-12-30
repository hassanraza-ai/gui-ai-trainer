import { useEffect, useRef, useState } from 'react';
import { Download, MonitorPlay, MousePointer2, Pause, Play, Scan, X } from 'lucide-react';
import { Modal } from '../App';
import { download } from '../data/download';
import { check, config, coverage, initial, keys, methods, profiles, rectangle, roles, type Region, type Role, type Setup } from './schema';
import Practice from './Practice';
import './vision.css';

const files=import.meta.glob('../../linux/forge3/*.{py,md,sh}',{query:'?raw',import:'default'});
const colors=['#9ae0ff','#75efba','#ffe381','#b690ff','#62efe9','#ff878d','#ffb462'];
const entries=Object.keys(roles) as Role[];
const tint=(k:Role)=>colors[entries.indexOf(k)];
type Source='sample'|'window'|'image';
function sample(c:CanvasRenderingContext2D,t:number) {
  const x=100+430*(.5+.5*Math.sin(t/1300));
  c.fillStyle='#0c1826';c.fillRect(0,0,720,405);
  for(let i=0;i<20;i++){c.fillStyle=i%2?'#172c3a':'#152838';c.fillRect(i*40,360-(i*37)%170,39,190);}
  c.fillStyle='#203e4e';c.fillRect(0,319,720,90);
  c.fillStyle='#405365';c.fillRect(34,36,220,18);
  c.fillStyle='#44dfa6';c.fillRect(34,36,220*(1-(t%15000)/22000),18);
  c.fillStyle='#f9e3ad';c.font='bold 30px monospace';c.fillText(String(Math.floor(t/1000)).padStart(5,'0'),566,55);
  c.fillStyle='#ffd057';c.fillRect(x,264,42,54);
  c.fillStyle='#212035';c.fillRect(x+19,276,18,7);
  c.fillStyle='#ad94f4';c.fillRect(600,190,6,128);c.fillRect(600,190,72,43);
  c.fillStyle='#acc3da';c.font='bold 16px monospace';c.fillText('SAMPLE   /   DRAG TO LABEL',32,380);
}
export default function Vision({close,games}:{close:()=>void;games:()=>void}) {
  const [screen,setScreen]=useState<'setup'|'practice'>('setup');
  const [source,setSource]=useState<Source>('sample');
  const [settings,set]=useState<Setup>(initial);
  const [role,select]=useState<Role>('bar');
  const [frozen,freeze]=useState(false);
  const [error,warn]=useState('');
  const [pending,busy]=useState(false);
  const view=useRef<HTMLCanvasElement>(null);
  const stream=useRef<MediaStream|null>(null);
  const video=useRef<HTMLVideoElement|null>(null);
  const still=useRef<ImageBitmap|null>(null);
  const origin=useRef<[number,number]|null>(null);
  const [draft,draw]=useState<ReturnType<typeof rectangle>>();
  const [metrics,measure]=useState<Record<string,number>>({});
  const token=useRef(0);
  const current=settings.regions.find(r=>r.role===role);
  const invalid=check(settings);
  function release(){
    token.current++;
    stream.current?.getTracks().forEach(t=>t.stop());stream.current=null;
    if(video.current)video.current.srcObject=null;
    video.current=null;still.current?.close();still.current=null;
  }
  function disconnect(){
    origin.current=null;draw(undefined);release();setSource('sample');freeze(false);busy(false);warn('');
  }
  useEffect(()=>release,[]);
  useEffect(()=>{
    if(screen!=='setup'||!view.current)return;
    const canvas=view.current,c=canvas.getContext('2d',{willReadFrequently:true})!;
    function frame(){
      if(document.hidden)return;
      if(!frozen && !origin.current) {
        if(source==='sample')sample(c,performance.now());
        else if(source==='window' && video.current?.readyState && video.current.readyState>=2)c.drawImage(video.current,0,0,720,405);
        else if(source==='image' && still.current)c.drawImage(still.current,0,0,720,405);
      }
      const result:Record<string,number>={};
      for(const r of settings.regions) if(!['field','score','restart'].includes(r.role)){
        result[r.role]=coverage(c.getImageData(Math.floor(r.x*720),Math.floor(r.y*405),Math.max(1,Math.floor(r.w*720)),Math.max(1,Math.floor(r.h*405))).data,r.color);
      }
      measure(result);
    }
    frame();const id=setInterval(frame,settings.profile==='lite'?240:125);
    return ()=>clearInterval(id);
  },[screen,source,frozen,settings]);
  async function capture(file?:File){
    origin.current=null;draw(undefined);release();warn('');busy(true);freeze(false);setSource('sample');
    const ticket=token.current;
    try{
      if(file){
        if(file.size>8*1024*1024||!['image/png','image/jpeg','image/webp'].includes(file.type))throw Error();
        const b=await createImageBitmap(file,{resizeWidth:720,resizeHeight:405});
        if(token.current!==ticket){b.close();return;}
        still.current=b;setSource('image');
      }else{
        const media=await navigator.mediaDevices.getDisplayMedia({video:{frameRate:{ideal:6,max:12}},audio:false});
        if(token.current!==ticket){media.getTracks().forEach(t=>t.stop());return;}
        stream.current=media;
        const v=document.createElement('video');v.muted=true;v.srcObject=media;video.current=v;
        media.getVideoTracks()[0].onended=()=>{if(token.current===ticket)disconnect();};
        await v.play();
        if(token.current===ticket)setSource('window');
      }
    }catch{
      if(token.current===ticket){release();busy(false);warn(file?'Use a PNG, JPEG or WebP under 8 MiB.':'Sharing unavailable or cancelled. Try a local screenshot or the sample.');}
    }finally{if(token.current===ticket)busy(false);}
  }
  const patch=(p:Partial<Setup>)=>set(s=>({...s,...p}));
  function put(r:Region){
    patch({regions:[...settings.regions.filter(x=>x.role!==r.role),r]});
  }
  function position(e:React.PointerEvent<HTMLCanvasElement>):[number,number] {
    const b=e.currentTarget.getBoundingClientRect();
    return [Math.min(1,Math.max(0,(e.clientX-b.left)/b.width)),Math.min(1,Math.max(0,(e.clientY-b.top)/b.height))];
  }
  function finish(e:React.PointerEvent<HTMLCanvasElement>){
    if(!origin.current)return;
    const rect=rectangle(...origin.current,...position(e));
    draw(undefined);origin.current=null;
    if(rect.w<.01||rect.h<.01){warn('Drag a larger rectangle around the feature.');return;}
    const [a,b,d]=e.currentTarget.getContext('2d')!.getImageData((rect.x+rect.w/2)*720,(rect.y+rect.h/2)*405,1,1).data;
    put({...rect,role,color:[a,b,d],weight:role==='end'?-3:1,threshold:.65});warn('');
  }
  async function bundle(){
    try {
      const {zipSync,strToU8}=await import('fflate');
      const contents:Record<string,Uint8Array>={'vision.json':strToU8(JSON.stringify(settings,null,2))};
      for(const [name,get] of Object.entries(files))contents[name.split('/').at(-1)!]=strToU8(await get() as string);
      if(!contents['forge.py']||!contents['start.sh']) throw Error();
      download(new Uint8Array(zipSync(contents)),'forge-linux.zip','application/zip');
    }catch{warn('Could not assemble the local trainer. Reconnect and reload Forge.');}
  }
  const options=(map:Record<string,string>)=>Object.entries(map).map(([k,v])=><option key={k} value={k}>{v}</option>);
  const json=JSON.stringify(settings,null,2);
  return <Modal title="Vision Trainer" close={close}>
    <div className="vision">
      <div className="v-row">
        <div className="row-actions">
          <button className="button" data-initial-focus aria-pressed={screen==='setup'} onClick={()=>setScreen('setup')}><Scan size={16}/>Window setup</button>
          <button className="button" aria-pressed={screen==='practice'} onClick={()=>{disconnect();setScreen('practice');}}>Practice library</button>
          <button className="button small" onClick={games}>Racing &amp; Game Lab</button>
        </div>
        <strong>FORGE 3.0</strong>
      </div>
      {screen==='practice'?<Practice/>:<>
        <div className="v-columns">
          <section>
            <div className="v-row"><h3>1. Choose your game</h3><span>{source==='window'?'Sharing · preview only':source==='image'?'Screenshot':'Local sample'}</span></div>
            <div className="row-actions">
              <button className="button primary" disabled={pending} onClick={()=>void capture()}><MonitorPlay size={17}/>Select window</button>
              <label className="button small">Open image<input hidden type="file" accept="image/png,image/jpeg,image/webp" onChange={e=>{const f=e.target.files?.[0];e.target.value='';if(f)void capture(f);}}/></label>
              {source!=='image'&&<button className="button small" onClick={()=>freeze(!frozen)}>{frozen?<Play size={14}/>:<Pause size={14}/>}{frozen?'Resume':'Freeze'}</button>}
              {(pending||source!=='sample')&&<button className="button small" onClick={disconnect}>Disconnect</button>}
            </div>
            <div className="v-frame">
              <canvas width="720" height="405" ref={view} aria-label="Draw reward regions" onPointerDown={e=>{
                e.currentTarget.setPointerCapture(e.pointerId);origin.current=position(e);
              }} onPointerMove={e=>{if(origin.current)draw(rectangle(...origin.current,...position(e)));}}
                onPointerUp={finish} onPointerCancel={()=>{origin.current=null;draw(undefined);}}/>
              {[...settings.regions,...(draft?[{...draft,role}]:[])].map((r,i)=><div key={i} className="v-box" style={{
                left:r.x*100+'%',top:r.y*100+'%',width:r.w*100+'%',height:r.h*100+'%',borderColor:tint(r.role)
              }}><span style={{background:tint(r.role)}}>{roles[r.role]}</span></div>)}
            </div>
            <p>Pick a region type, then drag over the preview. The center pixel sets the reference color. Freeze first for moving targets. Use the same game area and aspect ratio on Linux.</p>
            <div className="v-row"><h3>2. Define observations and rewards</h3><button className="button small" onClick={()=>patch({regions:[],restart:false})}>Clear regions</button></div>
            <div className="row-actions">{entries.map(k=><button key={k} className="button small" aria-pressed={role===k}
              onClick={()=>select(k)}><i style={{background:tint(k)}}/>{roles[k]}</button>)}</div>
            <p>{({field:'Crop the model view. Leave empty for the full window.',bar:'Reward changes in the area filled with the sampled color.',score:'Read changes in numeric digits with optional local Tesseract on Linux.',
              player:'Track a distinct player color inside this region.',goal:'Detect a finish marker by color coverage. With a player region, reward approaching it.',end:'Draw over a solid game-over indicator. A sustained color match ends the episode.',restart:'Draw over the restart button. Automatic clicking is off by default.'})[role]}</p>
            {current?<div className="v-card">
              <div className="v-row"><b>{roles[role]} {role in metrics?'· '+Math.round(metrics[role]*100)+'% match':''}</b>
                <button className="button small" onClick={()=>patch({regions:settings.regions.filter(r=>r.role!==role)})}><X size={14}/>Remove</button></div>
              <div className="v-inputs">{(['x','y','w','h'] as const).map((k,i)=><label key={k}>{['Left','Top','Width','Height'][i]} %
                <input type="number" min={i<2?0:1} max="100" value={Math.round(current[k]*100)} onChange={e=>{
                  const next={...current,[k]:Math.min(i<2 ? .99 : 1,Math.max(i<2?0:.01,+e.target.value/100))};
                  next.w=Math.min(next.w,1-next.x);next.h=Math.min(next.h,1-next.y);put(next);
                }}/></label>)}</div>
              {!['field','restart'].includes(role)&&<label>Reward weight · {current.weight}<input type="range" min="-10" max="10" step=".5" value={current.weight}
                onChange={e=>put({...current,weight:+e.target.value})}/></label>}
              {['end','goal'].includes(role)&&<label>Activation · {Math.round(current.threshold*100)}%<input type="range" min=".05" max="1" step=".05" value={current.threshold}
                onChange={e=>put({...current,threshold:+e.target.value})}/></label>}
              {!['score','field','restart'].includes(role)&&<label>Target color <input type="color" value={'#'+current.color.map(v=>v.toString(16).padStart(2,'0')).join('')} onChange={e=>{
                const n=parseInt(e.target.value.slice(1),16);put({...current,color:[n>>16,n>>8&255,n&255]});
              }}/></label>}
            </div>:<button className="button small" onClick={()=>put({role,x:.25,y:.25,w:.5,h:.5,color:[68,223,166],threshold:.65,weight:role==='end'?-3:1})}>Add region with coordinates</button>}
          </section>
          <section className="v-card">
            <h3>3. Configure training</h3>
            <label>Device profile<select value={settings.profile} onChange={e=>patch({profile:e.target.value as Setup['profile'],gpu:false})}>{options(profiles)}</select></label>
            <label>Game keys<select value={settings.layout} onChange={e=>patch({layout:e.target.value as Setup['layout']})}>{options(keys)}</select></label>
            <label>Learning algorithm<select value={settings.method} onChange={e=>patch({method:e.target.value as Setup['method']})}>{options(methods)}</select></label>
            <p>{settings.method==='auto'?'Auto uses lightweight Q-learning on Lite or small layouts, and neuroevolution for larger controls.':
              ['dqn','ppo','sac'].includes(settings.method)?'Needs optional PyTorch. SAC maps one continuous steering value to a short left or right press.':
              'Runs locally on CPU. Teach records only configured actions while the selected game has focus.'}</p>
            {settings.profile!=='lite'&&['dqn','ppo','sac'].includes(settings.method)&&<label><input type="checkbox" checked={settings.gpu} onChange={e=>patch({gpu:e.target.checked})}/> Use CUDA when available</label>}
            <label><input type="checkbox" checked={settings.restart} onChange={e=>patch({restart:e.target.checked})}/> Restart automatically after game over</label>
            <div className="v-row"><b>{settings.regions.length} {settings.regions.length===1?'region':'regions'}</b>
              <button className="button small" onClick={()=>download(json,'vision.json','application/json')}>Save setup</button>
              <label className="button small">Load setup<input hidden type="file" accept=".json" onChange={async e=>{
                const f=e.target.files?.[0];e.target.value='';if(!f)return;
                try{if(f.size>16384)throw Error();const s=config.parse(JSON.parse(await f.text()));set(s);select(s.regions[0]?.role??'bar');warn('');}
                catch{warn('Choose a valid Forge vision setup under 16 KiB.');}
              }}/></label>
            </div>
            <h3>4. Train on Linux</h3>
            <p>The browser only previews the window. For desktop control, download the companion, extract it and run <code>bash start.sh</code> in that folder. The ZIP includes your settings and a practice window.</p>
            {invalid&&<p role="alert">{invalid}</p>}
            <button className="button primary" disabled={!!invalid} onClick={()=>void bundle()}><Download size={16}/>Download Linux trainer</button>
            <p>On Ubuntu, Xorg can target an existing game. Wayland starts a separate X11 game display. Native Wayland windows are preview-only. F8 stops control.</p>
            <a href="https://github.com/hassanraza-ai/gui-ai-trainer/blob/main/linux/forge3/README.md" target="_blank" rel="noreferrer">Linux setup and controls ↗</a>
          </section>
        </div>
        {error&&<p role="alert">{error}</p>}
      </>}
    </div>
  </Modal>;
}
