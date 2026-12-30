import { useEffect, useRef, useState } from 'react';
import { CarFront, Download, Flag, Gamepad2, Gem, Play, Send, Upload } from 'lucide-react';
import { Modal } from '../App';
import { download, safeFilename } from '../data/download';
import { actions, courseError, example, limit, random, reset, starter, step, title, type Frame, type Game } from './world';
import { defaults, evaluate, testSeed, trials, type Checkpoint, type Method, type Progress, type Settings } from './learn';
import { agentFile, controller, gameFile, maxBytes, parseFile } from './exchange';
import { Arena, brushes, Curve, paint, type Brush } from './Arena';
import Live from './live/Live';
import './lab.css';

const methods = {
  q: ['Q-learning', 'Learn from the best move available next. A good first choice.'],
  sarsa: ['SARSA', 'Learn from the next move actually tried, including mistakes during exploration.'],
  mc: ['Monte Carlo', 'Finish each run, then learn from the rewards that followed each first move in a state.'],
};
const hints = {
  sky: 'Lift adds upward speed. Glide adds gravity. Cross a beacon every five moves within three levels of its center. Stay in the sky for 16 beacons.',
  road: 'Steer left, straight or right. Stay within two lanes of the center for 80 bends. Driving near the center earns more reward.',
  course: 'Find the flag in 60 steps. Walls block movement. Hazards end a run. Take a short route to keep more points.',
  custom: 'Each move leads to a state and adds its reward to the score. Win or loss ends the run. The time limit is 100 moves.',
};
const unit = (g: Game) => g.kind === 'sky' ? 'beacons' : g.kind === 'road' ? 'bends' : 'points';
const presets = [{ kind: 'sky' }, { kind: 'road' }, starter, example] satisfies Game[];
const icons = [Send, CarFront, Flag, Gem];
type Comparison = { method: Method; seed: number; score: number; count: number; random: number };
const initial = { ...defaults, ...(matchMedia('(max-width: 650px)').matches || (navigator.hardwareConcurrency || 2) <= 4 ?
  { lite: true, episodes: 800 } : {}) };

export default function GameLab({ close, vision }: { close: () => void; vision: () => void }) {
  const [classic, setClassic] = useState(false);
  return classic ? <StepLab close={close} back={()=>setClassic(false)}/> : <Live vision={vision} close={close} classic={()=>setClassic(true)}/>;
}

function StepLab({ close, back }: { close: () => void; back: () => void }) {
  const [game, setGame] = useState<Game>(presets[0]);
  const [settings, setSettings] = useState<Settings>(initial);
  const [phase, setPhase] = useState<'Ready' | 'Training' | 'Paused' | 'Stopped' | 'Trained' | 'Loaded'>('Ready');
  const [progress, setProgress] = useState<Progress>();
  const [checkpoint, setCheckpoint] = useState<Checkpoint>();
  const [history, setHistory] = useState<Comparison[]>([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [brush, setBrush] = useState<Brush>('#');
  const [editing, setEditing] = useState(false);
  const [manual, setManual] = useState<Frame>();
  const [playing, setPlaying] = useState(false);
  const [cursor, setCursor] = useState(0);
  const [speed, setSpeed] = useState(1);
  const rng = useRef(random(0));
  const worker = useRef<Worker | null>(null);
  const picker = useRef<HTMLInputElement>(null);
  const active = phase === 'Training' || phase === 'Paused';
  const locked = active || loading;
  const reason = game.kind === 'course' ? courseError(game.tiles) : '';
  const frames = progress?.frames;
  const seed = checkpoint?.settings.seed ?? settings.seed;
  const preview = reset(game, random(testSeed(seed, 0)));
  const frame = manual ?? (editing ? preview : frames?.[Math.min(cursor, frames.length - 1)]) ?? preview;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

  useEffect(() => {
    function hide() {
      if (document.hidden && worker.current) {
        worker.current.postMessage({ type: 'pause' });
        setPhase('Paused');
      }
      if (document.hidden) setPlaying(false);
    }
    document.addEventListener('visibilitychange', hide);
    return () => {
      document.removeEventListener('visibilitychange', hide);
      worker.current?.terminate();
      worker.current = null;
    };
  }, []);

  useEffect(() => {
    if (!playing || !frames) return;
    if (cursor >= frames.length - 1) { setPlaying(false); return; }
    const timer = setTimeout(() => setCursor(i => i + 1), (game.kind === 'custom' ? 950 : 225) / speed);
    return () => clearTimeout(timer);
  }, [playing, frames, cursor, speed, game.kind]);

  function resetView() {
    setManual(undefined);
    setCursor(0);
    setPlaying(false);
    setEditing(false);
    setError('');
  }
  function choose(g: Game, edit = false) {
    resetView();
    setGame(g);
    setPhase('Ready');
    setProgress(undefined);
    setCheckpoint(undefined);
    setHistory([]);
    setEditing(edit);
  }
  function stop() {
    worker.current?.terminate();
    worker.current = null;
    setPhase('Stopped');
    setProgress(undefined);
    setCursor(0);
    if (checkpoint) restore(checkpoint);
  }
  function start(prior?: Checkpoint) {
    if (worker.current || reason) return;
    resetView();
    setProgress(undefined);
    setPhase('Training');
    try {
      const w = new Worker(new URL('./practice.worker.ts', import.meta.url), { type: 'module' });
      worker.current = w;
      w.onmessage = ({ data }: MessageEvent<Progress>) => {
        if (worker.current !== w) return;
        setProgress(data);
        if (data.checkpoint) {
          w.terminate();
          worker.current = null;
          setCheckpoint(data.checkpoint);
          setHistory(old => [{ method: settings.method, seed: settings.seed, score: data.agent.score,
            count: data.checkpoint!.count, random: data.baseline.score }, ...old].slice(0, 6));
          setPhase('Trained');
          setCursor(0);
          setPlaying(!reduced && !document.hidden);
        } else if (!reduced) setCursor(i => (i + 1) % data.frames.length);
      };
      w.onerror = () => {
        if (worker.current === w) { stop(); setError('Training stopped. Try Lite mode or reopen Game Lab.'); }
      };
      w.postMessage({ type: 'start', game, settings, prior });
    } catch { stop(); setError('This browser could not start the training worker.'); }
  }
  function restore(cp: Checkpoint) {
    const { game: g, settings: s } = cp;
    const { frames: sample, result } = evaluate(g, s.seed, new Map(cp.values));
    setProgress({ count: cp.count, baseline: evaluate(g, s.seed).result, agent: result, states: cp.values.length,
      frames: sample, curve: [], recent: 0, checkpoint: cp });
    setCheckpoint(cp);
    setPhase('Loaded');
  }
  async function open(file: File) {
    setLoading(true);
    try {
      if (file.size > maxBytes) throw Error('Choose a game or agent JSON up to 1 MiB.');
      const data = parseFile(await file.text());
      choose(data.game);
      if (data.checkpoint) { setSettings(data.checkpoint.settings); restore(data.checkpoint); }
    } catch (err) { setError(err instanceof Error ? err.message : 'Cannot open this file.'); }
    finally { setLoading(false); }
  }
  function tryGame() {
    resetView();
    rng.current = random(testSeed(seed, 0));
    setManual(reset(game, rng.current));
  }
  const filename = safeFilename(title(game));
  function tune(patch: Partial<Settings>) { setSettings(s => ({ ...s, ...patch })); }
  const finished = !active && progress && !manual && !editing;
  return <Modal title="Game Lab" close={close}>
    <div className="gl">
      <button className="button small" disabled={locked} onClick={back}>Back to live games</button>
      <div className="gl-tabs">
        {presets.map((g,i) => {
          const Icon = icons[i];
          return <button key={g.kind} className="button" aria-pressed={game.kind === g.kind} disabled={locked}
            onClick={() => { if (game.kind !== g.kind) choose(g); }}><Icon size={17}/>{g.kind === 'custom' ? 'Your game' : title(g)}</button>;
        })}
      </div>
      {error && <p className="gl-error" role="alert">{error}</p>}
      <div className="gl-columns">
        <div className="gl-left">
          <div className="gl-top"><h3>{title(game)}</h3><span>{manual ? 'Your turn' : active ? 'Policy preview' : finished ? 'Test run 1' : editing ? 'Editing' : 'Preview'}</span></div>
          <div className="gl-stage"><Arena game={game} f={frame} onPaint={editing && game.kind === 'course' && !locked ?
            i => choose(paint(game, i, brush), true) : undefined}/></div>
          <div className="gl-readout"><b>{+frame.score.toFixed(2)} {unit(game)}</b>
            <span>Move {frame.tick}/{limit(game)}</span>
            <span>{frame.end !== 'play' ? ({win:'Finished',loss:'Lost',timeout:'Time up'})[frame.end] :
              frame.last < 0 ? 'Start' : actions(game)[frame.last]}</span></div>
          {manual && <div className="row-actions">{actions(game).map((action,i) =>
            <button key={action} className="button primary" disabled={manual.end !== 'play'} onClick={() => {
              const f = { ...manual }; step(game, f, i, rng.current); setManual(f);
            }}>{action}</button>)}</div>}
          {editing && game.kind === 'course' && <div className="gl-paint">
            <p>Pick a tool and tap tiles. Editing clears the current results.</p>
            <div className="row-actions">{(Object.keys(brushes) as Brush[]).map(b =>
              <button key={b} className="button small" aria-pressed={brush === b} onClick={() => setBrush(b)}>{brushes[b]}</button>)}
              <button className="button small" onClick={() => choose(starter, true)}>Reset course</button></div>
          </div>}
          {reason && <p className="gl-error" role="alert">{reason}</p>}
          <div className="row-actions">
            {finished && <><button className="button small" onClick={() => {
              if (playing) setPlaying(false);
              else { if (cursor >= progress.frames.length-1) setCursor(0); setPlaying(true); }
            }}>{playing ? 'Pause replay' : cursor && cursor < progress.frames.length-1 ? 'Resume replay' : 'Replay agent'}</button>
              <button className="button small" onClick={() => setSpeed(speed === 1 ? 2 : speed === 2 ? 4 : 1)} aria-label="Replay speed">{speed}×</button>
              <input type="range" aria-label="Replay move" min="0" max={progress.frames.length-1} value={cursor}
                onChange={e => { setPlaying(false); setCursor(+e.target.value); }}/>
            </>}
            {!locked && <button className="button small" disabled={!!reason} onClick={tryGame}>{manual ? 'Try again' : 'Play yourself'}</button>}
            {manual && <button className="button small" onClick={resetView}>End play</button>}
            {!locked && game.kind === 'course' && <button className="button small" onClick={() => {
              resetView(); setEditing(!editing);
            }}>{editing ? 'Done editing' : 'Edit course'}</button>}
          </div>
          <p className="gl-hint">{hints[game.kind]}</p>
          {game.kind === 'custom' && <p className="gl-hint">Try the included Crystal vault or import your own game below. Each move shows its next state, reward and outcome.</p>}
        </div>
        <div className="gl-right">
          <div className="gl-top"><h3>Teach the agent</h3><span role="status">{phase}</span></div>
          <label className="field">Learning algorithm<select disabled={locked} value={settings.method}
            onChange={e => tune({ method: e.target.value as Method })}>{(Object.keys(methods) as Method[]).map(m =>
              <option key={m} value={m}>{methods[m][0]}</option>)}</select></label>
          <p className="gl-hint">{methods[settings.method][1]}</p>
          <div className="gl-top">
            <label><input type="checkbox" checked={settings.lite} disabled={locked} onChange={e =>
              tune({ lite: e.target.checked, episodes: e.target.checked ? 800 : 1200 })}/> Lite mode</label>
            <small>{settings.episodes} episodes</small>
          </div>
          <details><summary>Training settings</summary>
            <div className="gl-options">
              <label>Practice episodes<select disabled={locked} value={settings.episodes} onChange={e => tune({episodes: +e.target.value})}>
                {[...new Set([40, 200, 400, 800, 1200, 2500, 5000, settings.episodes])].sort((a,b)=>a-b).map(n => <option key={n}>{n}</option>)}
              </select></label>
              <label>Seed<input disabled={locked} type="number" value={settings.seed} min={0} max={999999}
                onChange={e => tune({seed: Math.max(0, Math.min(999999, Math.floor(+e.target.value)))})}/></label>
            </div>
            <label>Initial exploration · {Math.round(settings.explore*100)}%
              <input type="range" min={0} max={1} step={0.05} disabled={locked} value={settings.explore}
                onChange={e => tune({explore: +e.target.value})}/></label>
            <p className="gl-hint">An episode is one practice run. Exploration tries random moves and fades over time. Reuse a seed for a fair comparison. Lite starts with fewer episodes and slower updates.</p>
          </details>
          <div className="gl-buttons">
            {active ? <>
              <button className="button primary" onClick={() => {
                worker.current?.postMessage({ type: phase === 'Paused' ? 'resume' : 'pause' });
                setPhase(phase === 'Paused' ? 'Training' : 'Paused');
              }}>{phase === 'Paused' ? 'Resume training' : 'Pause training'}</button>
              <button className="button" onClick={stop}>Stop training</button>
            </> : <>
              <button className="button primary" disabled={!!reason || loading} onClick={() => start()}><Play size={16}/>Train agent</button>
              {checkpoint && checkpoint.settings.method === settings.method &&
                <button className="button" disabled={loading} onClick={() => start(checkpoint)}>Train more</button>}
            </>}
          </div>
          {active && <><progress aria-label="Practice progress" max={settings.episodes} value={progress?.count ?? 0}/>
            <small>{progress?.count ?? 0} / {settings.episodes} practice episodes</small></>}
          {!progress && <p className="gl-hint">Choose Train agent to start fresh. Practice runs locally on one CPU worker and pauses when you switch tabs.</p>}
          {progress && <div className="gl-report">
            <div className="gl-top"><b>Average {unit(game)}</b><small>{trials} test runs</small></div>
            <div className="gl-scores">
              <div>Random<strong>{progress.baseline.score.toFixed(2)}</strong></div>
              <div>Agent<strong>{progress.agent.score.toFixed(2)}</strong></div>
              <div>Wins<strong>{progress.agent.wins}/{trials}</strong></div>
            </div>
            <small>Same test runs · {progress.states} states learned</small>
            {!!progress.curve.length && <><Curve points={progress.curve}/><small>Recent training reward · {progress.recent.toFixed(2)}</small></>}
            {finished && <p className="gl-hint">{progress.agent.score > progress.baseline.score ? 'Ahead of random play.' :
              'No improvement yet. Try more practice or adjust exploration.'} Replay shows the first test run.</p>}
          </div>}
        </div>
      </div>
      {history.length > 0 && <details><summary>Compare recent runs ({history.length})</summary>
        <p className="gl-hint">Last six results for this game. Match the seed and episode count to compare methods.</p>
        {history.map((h,i) => <p key={i}>{methods[h.method][0]} · seed {h.seed} · {h.count} episodes · {h.score.toFixed(2)} vs {h.random.toFixed(2)} random</p>)}
      </details>}
      <div className="gl-files">
        <div className="gl-top"><h3>Use your own game</h3><Gamepad2 size={19}/></div>
        <p className="gl-hint">Import a game or saved agent. Save your agent before closing or changing games. Files stay on this device.</p>
        <div className="row-actions">
          <input type="file" accept=".json" aria-label="Game or agent JSON" hidden ref={picker} disabled={locked} onChange={e => {
            const file = e.target.files?.[0]; e.target.value = ''; if (file) void open(file);
          }}/>
          <button className="button small" disabled={locked} onClick={() => picker.current?.click()}><Upload size={15}/>Open JSON</button>
          <button className="button small" disabled={!!reason} onClick={() => download(gameFile(game), filename+'.game.json', 'application/json')}>Save game</button>
          {checkpoint && !active && <>
            <button className="button small" onClick={() => download(agentFile(checkpoint), filename+'.agent.json', 'application/json')}><Download size={15}/>Save agent</button>
            <button className="button small" onClick={() => download(controller(checkpoint), filename+'.mjs', 'text/javascript')}>Export JavaScript</button>
          </>}
        </div>
        {checkpoint && !active && <small>{methods[checkpoint.settings.method][0]} · {checkpoint.count} episodes · seed {checkpoint.settings.seed}</small>}
        <details><summary>Connect a game you built</summary>
          <p>Start with a small game that has named situations and a fixed set of moves. For each situation, specify what each move does. State 0 starts the game.</p>
          <ol><li><button className="text-button" onClick={() => download(gameFile(example), 'crystal-vault.game.json', 'application/json')}>Download the example JSON</button> and edit the names, actions and moves. Each move lists the next state index, reward and outcome.</li>
            <li>Open JSON, train and export JavaScript. Import the module in your game and call <code>act('Courtyard')</code> with the current state name.</li>
            <li>Apply the action it returns. Use <code>knows(state)</code> to check coverage. Unknown states use the first action.</li></ol>
          <a target="_blank" rel="noreferrer" href="https://github.com/hassanraza-ai/gui-ai-trainer/blob/main/docs/game-lab/README.md">Game format and playable example ↗</a>
        </details>
      </div>
    </div>
  </Modal>;
}
