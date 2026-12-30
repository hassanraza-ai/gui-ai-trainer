// Runs only in a separately downloaded game copy that its owner opens.
(function forgePanel(options) {
  const panel = document.createElement('aside');
  panel.style.cssText='position:fixed;z-index:2147483647;bottom:8px;right:8px;max-width:calc(100vw - 16px);display:block';
  document.body.append(panel);
  const ui=panel.attachShadow({mode:'open'});
  ui.innerHTML = `<style>
    section{box-sizing:border-box;width:min(315px,calc(100vw - 16px));background:#141b24f5;color:#f6efdf;font:14px system-ui;padding:14px;border:1px solid #455160;border-radius:16px}
    header,nav{display:flex;gap:6px;align-items:center;justify-content:space-between}
    nav{flex-wrap:wrap;margin-top:9px}
    button{background:#303947;color:#fff5e6;border:1px solid #4c5665;border-radius:7px;min-height:34px;padding:6px;cursor:pointer;font:inherit;flex:auto}
    button[aria-pressed=true]{color:#151719;background:#ffb970}
    header button{flex:none}output,small{display:block;margin-top:7px;line-height:1.4;color:#96dfc2}
    small{color:#bdc7da}canvas{image-rendering:pixelated;border-radius:4px;display:block;width:100%;height:65px;background:#000;margin:9px 0}
    </style>
    <section><header><strong>Forge · Live coach</strong><button id="fold">Hide</button></header>
    <div id="controls"><canvas width="16" height="10"></canvas>
    <nav><button id="human">Teach</button><button id="train">AI learns</button><button id="play">AI plays</button><button id="stop">Stop</button></nav>
    <output aria-live="off">Choose Teach to demonstrate controls.</output>
    <nav><button id="good">Reward +1</button><button id="bad">Penalty −1</button></nav>
    <nav><button id="save">Save AI</button><button id="load">Load AI</button><input type="file" hidden accept=".json"></nav>
    <small></small></div></section>`;
  const $=q=>ui.querySelector(q), status=$('output');
  const screen=$('canvas').getContext('2d',{willReadFrequently:true});
  const keys=options.keys;
  const dims=321;
  let weights=keys.map(()=>Array(dims).fill(0));
  let last=null, previousPixels=null, mode='stop', held=0, manual=0, score=null, steps=0, feedback=0;
  const hint=$('small');
  hint.textContent='Keys · '+keys.slice(1).join(' / ')+' · '+(options.score?'Score from #'+options.score:'Use reward and penalty to teach.');
  const source=()=>document.querySelector('canvas');
  const getScore=()=>{
    const label=options.score&&document.getElementById(options.score);
    const value=label && label.textContent.replace(/,/g,'').match(/[-+]?\d+(?:\.\d+)?/);
    return value ? Number(value[0]) : null;
  };
  function key(index,type) {
    if(!index)return;
    const code=keys[index];
    const key=code==='Space'?' ':code.startsWith('Key')?code.slice(3).toLowerCase():code;
    const keyCode=code==='Space'?32:code.startsWith('Key')?code.charCodeAt(3):({ArrowLeft:37,ArrowRight:39,ArrowUp:38,ArrowDown:40})[code];
    const event=new KeyboardEvent(type,{key,code,keyCode,which:keyCode,bubbles:true,cancelable:true});
    (source()||document).dispatchEvent(event);
  }
  function press(a) {
    if(held!==a) {key(held,'keyup');held=a;key(a,'keydown');}
  }
  function change(next) {
    press(0);mode=next;last=null;manual=0;score=getScore();previousPixels=null;feedback=0;
    for(const id of ['human','train','play','stop'])$('#'+id).setAttribute('aria-pressed',String(mode===id));
    if(mode==='stop')status.textContent='Stopped · controls released';
  }
  function sense() {
    const game=source();
    if(!game || !game.width || !game.height) throw Error('No playable canvas found.');
    screen.drawImage(game,0,0,16,10);
    const data=screen.getImageData(0,0,16,10).data;
    const values=[];
    for(let i=0;i<data.length;i+=4) values.push((data[i]+data[i+1]+data[i+2])/765);
    const mean=values.reduce((n,v)=>n+v,0)/values.length;
    const x=[1,...values.map(v=>v-mean),...values.map((v,i)=>previousPixels?2*(v-previousPixels[i]):0)];
    previousPixels=values;
    const norm=Math.sqrt(x.reduce((n,v)=>n+v*v,0));
    return x.map(v=>v/norm);
  }
  const predict=x=>weights.map(w=>w.reduce((q,v,i)=>q+v*x[i],0));
  function adjust(a,x,delta) {
    const w=weights[a];
    for(let i=0;i<dims;i++)w[i]=Math.max(-32,Math.min(32,w[i]+x[i]*delta));
  }
  function tick(){
    if(mode==='stop')return;
    try {
      const x=sense(), q=predict(x);
      const best=q.indexOf(Math.max(...q)), now=getScore();
      const reward=feedback+(score===null||now===null?0:Math.max(-1,Math.min(1,now-score)));
      score=now;feedback=0;
      if(last && mode==='train')adjust(last.a,last.x,.24*(reward+.85*q[best]-predict(last.x)[last.a]));
      let a=best;
      if(mode==='human') {
        a=manual;
        if(a!==best && (a!==0 || steps%4===0)) {adjust(a,x,.28);adjust(best,x,-.28);}
      } else {
        if(mode==='train'&&Math.random()<.22)a=Math.floor(Math.random()*keys.length);
        press(a);
      }
      last={a,x};
      if(mode!=='play')steps++;
      status.textContent=keys[a]+' · '+steps+' samples · '+(now===null?'manual rewards':'score '+now)+' · reward '+reward;
    }catch(err) {
      change('stop');status.textContent=err.name==='SecurityError'?'Canvas is protected. Use local images.':'Cannot read the first canvas. Start the game first.';
    }
  }
  for (const id of ['human','train','play','stop'])$('#'+id).onclick=()=>change(id);
  $('#fold').onclick=()=>{$('#controls').hidden=!$('#controls').hidden;$('#fold').textContent=$('#controls').hidden?'Show':'Hide';};
  for (const id of ['good','bad'])$('#'+id).onclick=()=>{
    if(mode==='train')feedback+=id==='good'?1:-1;
    else status.textContent='Choose AI learns to give rewards.';
  };
  function demonstrate(e) {
    if(!e.isTrusted || mode!=='human') return;
    const i=keys.indexOf(e.code);
    if(i>0) {if(e.type==='keydown')manual=i;else if(manual===i)manual=0;}
  }
  addEventListener('keydown',demonstrate,true);
  addEventListener('keyup',demonstrate,true);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)change('stop');});
  addEventListener('pagehide',()=>change('stop'));
  $('#save').onclick=()=>{
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([JSON.stringify({format:'forge-vision-1',weights,steps,keys})],{type:'application/json'}));
    a.download='my-game.ai.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  $('#load').onclick=()=>{change('stop');$('input').click();};
  $('input').onchange=async e=>{
    const file=e.target.files[0];e.target.value='';if(!file)return;
    try{
      if(file.size>262144)throw Error();
      const d=JSON.parse(await file.text());
      if(d.format!=='forge-vision-1'||JSON.stringify(d.keys)!==JSON.stringify(keys)||!Number.isSafeInteger(d.steps)||d.steps<0||
        !Array.isArray(d.weights)||d.weights.length!==keys.length||!d.weights.every(row=>Array.isArray(row)&&row.length===dims&&row.every(v=>Number.isFinite(v)&&Math.abs(v)<=32))) throw Error();
      weights=d.weights;steps=d.steps;status.textContent='Loaded '+steps+' samples';
    }catch{status.textContent='Invalid file or incompatible controls.';}
  };
  change('stop');setInterval(tick,120);
})(FORGE_OPTIONS);
