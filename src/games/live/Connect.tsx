import { useState } from 'react';
import { download } from '../../data/download';
import program from './coach.js?raw';
import example from './freight.html?raw';

const layouts = {
  'Left / right': ['ArrowLeft','ArrowRight'],
  'Left / right / jump': ['ArrowLeft','ArrowRight','Space'],
  'Four arrows': ['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'],
  'WASD': ['KeyA','KeyD','KeyW','KeyS'],
  'Space only': ['Space'],
};
function attach(html:string,keys:string[],score:string,name:string) {
  const config=JSON.stringify({keys:['Neutral',...keys],score});
  const js=program.replace('FORGE_OPTIONS',config);
  download(html+'\n<script>\n'+js+'\n</script>\n',name+'.coach.html','text/html;charset=utf-8');
}

export default function Connect() {
  const [layout,setLayout]=useState<keyof typeof layouts>('Left / right');
  const [score,setScore]=useState('score');
  const [file,setFile]=useState<File>();
  const [message,setMessage]=useState('');
  async function build() {
    if(!file)return;
    try{
      if(file.size>8*1024*1024||!(/\.html?$/i.test(file.name)))throw Error('Choose a single HTML game under 8 MiB.');
      if(score&&!/^[a-zA-Z0-9_-]{1,64}$/.test(score))throw Error('Use the score element ID without a #, or leave the field empty.');
      const html=await file.text();
      if(!/<(?:canvas|script)\b/i.test(html))throw Error('This file needs a playable canvas game.');
      attach(html,layouts[layout],score,file.name.replace(/\.html?$/i,''));
      setMessage('Open the downloaded copy in your browser. Start the game and select AI learns.');
    }catch(err){setMessage(err instanceof Error?err.message:'Could not read your game.');}
  }
  return <div className="live-connect">
    <h3>Give the AI your browser game</h3>
    <p>Start with a self-contained HTML game you made or trust. Forge adds a control panel to a separate download. Your original stays unchanged.</p>
    <div className="live-row">
      <div><b>Try Orbital Freight</b><p>Catch falling cells with a keyboard-controlled collector. Score feedback is connected.</p></div>
      <button className="button" onClick={()=>attach(example,layouts['Left / right'],'score','orbital-freight')}>Download practice game</button>
    </div>
    <div className="live-settings">
      <label>1. Choose a game<input type="file" accept=".html,.htm" onChange={e=>{setFile(e.target.files?.[0]);setMessage('');}}/></label>
      <label>2. Match its keys<select value={layout} onChange={e=>setLayout(e.target.value as keyof typeof layouts)}>
        {Object.keys(layouts).map(k=><option key={k}>{k}</option>)}
      </select></label>
      <label>3. Score element ID (optional)<input value={score} maxLength={64} placeholder="Leave blank for manual rewards" onChange={e=>setScore(e.target.value)}/></label>
    </div>
    <button className="button primary" onClick={build} disabled={!file}>Download game with AI controls</button>
    {message&&<p role="status">{message}</p>}
    <p><b>Open the downloaded HTML.</b> Press Teach and demonstrate the keys. Use AI learns to pass control to the agent. It reads the first canvas as a small image and sends keyboard events inside the game. Reward good moves and penalize bad ones, or let changes in a numeric score provide feedback.</p>
    <p><b>AI plays</b> uses the learned policy without exploration. Stop releases the keys. Save AI before closing. Restart ended games with their usual controls.</p>
    <small>Only open files you trust. The copy runs the original scripts locally. Games that block synthetic keys, restrict scripts, use protected pixels, or require external assets may be incompatible. This cannot control other tabs or installed games. Visual learning is experimental and results vary.</small>
  </div>;
}
