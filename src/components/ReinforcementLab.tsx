import { useEffect, useRef, useState } from 'react';
import { Download, Pause, Play, RotateCcw, Square } from 'lucide-react';
import { Modal } from '../App';
import { download } from '../data/download';
import { cell, directions, environments, goal, replay, size, startState, states, type Environment, type Episode, type Policy } from '../rl/grid';
import type { GridOrder, GridUpdate } from '../rl/train.worker';
import { MetricsChart } from './MetricsChart';
import { NumberField } from './ModelBuilder';

const arrows = ['↑', '→', '↓', '←'];

export function ReinforcementLab({ close }: { close: () => void }) {
  const [environment, setEnvironment] = useState<Environment>('maze');
  const [episodes, setEpisodes] = useState(300);
  const [seed, setSeed] = useState(42);
  const [history, setHistory] = useState<Episode[]>([]);
  const [policy, setPolicy] = useState<Policy>();
  const [status, setStatus] = useState<'ready' | 'running' | 'paused' | 'complete' | 'error'>('ready');
  const [path, setPath] = useState<number[]>([]);
  const [position, setPosition] = useState(0);
  const worker = useRef<Worker | null>(null);
  const requested = useRef(false);

  useEffect(() => () => worker.current?.terminate(), []);
  useEffect(() => {
    if (!path.length || position >= path.length - 1) return;
    const timer = window.setTimeout(() => setPosition(value => value + 1), 180);
    return () => window.clearTimeout(timer);
  }, [path, position]);

  function tell(order: GridOrder) {
    worker.current?.postMessage(order);
  }

  function start() {
    if (worker.current) return;
    const instance = new Worker(new URL('../rl/train.worker.ts', import.meta.url), { type: 'module' });
    requested.current = false;
    worker.current = instance;
    setHistory([]);
    setPolicy(undefined);
    setPath([]);
    setPosition(0);
    setStatus('running');
    instance.onmessage = ({ data }: MessageEvent<GridUpdate>) => {
      if (data.type === 'paused') { setStatus(data.value ? 'paused' : 'running'); return; }
      setPolicy(data.policy);
      setHistory(value => [...value, ...data.runs]);
      if (data.type === 'done') {
        instance.terminate();
        worker.current = null;
        setStatus(requested.current ? 'ready' : 'complete');
      }
    };
    instance.onerror = () => { instance.terminate(); worker.current = null; setStatus('error'); };
    tell({ type: 'start', episodes, seed, environment });
  }

  const busy = status === 'running' || status === 'paused';
  const tail = history.slice(-20);
  const successful = tail.reduce((sum, item) => sum + Number(item.reached), 0);
  const current = path[position] ?? startState;
  const traveled = new Set(path.slice(0, position + 1));
  return <Modal title="Grid-world lab" close={close}><div className="form-stack">
    <p>Use Q-learning to find the goal. Walls block motion. Penalty cells lower the episode reward.</p>
    <label>Environment<select value={environment} disabled={busy} onChange={event => {
      setEnvironment(event.target.value as Environment);
      setPolicy(undefined);
      setHistory([]);
      setPath([]);
      setPosition(0);
      setStatus('ready');
    }}>{Object.entries(environments).map(([id, item]) => <option key={id} value={id}>{item.name}</option>)}</select></label>
    <div className="field-grid">
      <NumberField label="Episodes" value={episodes} min={20} max={2000} step={10} update={setEpisodes} />
      <NumberField label="Random seed" value={seed} min={0} max={2147483600} update={setSeed} />
    </div>
    <div className="row-actions">
      <button className="button primary" disabled={busy} onClick={start}><Play size={16} /> Train policy</button>
      <button className="button" disabled={!busy} onClick={() => tell({ type: status === 'paused' ? 'resume' : 'pause' })}><Pause size={15} /> {status === 'paused' ? 'Resume' : 'Pause'}</button>
      <button className="button" disabled={!busy} onClick={() => { requested.current = true; tell({ type: 'cancel' }); }}><Square size={15} /> Stop</button>
      <button className="button" disabled={!policy || busy} onClick={() => { if (policy) { setPath(replay(policy)); setPosition(0); } }}><RotateCcw size={15} /> Run policy</button>
      <button className="button" disabled={!policy || busy} onClick={() => download(JSON.stringify({ version: 1, format: 'forge-grid-policy', ...policy }, null, 2), 'forge-grid-policy.json', 'application/json')}><Download size={15} /> Policy JSON</button>
    </div>
    <p role="status" className="muted">{status === 'error' ? 'Training worker stopped.' : `${history.length} episodes completed${tail.length ? ` · ${successful}/${tail.length} recent episodes reached the goal` : ''}`}</p>
    <div className="rl-board" role="img" aria-label={`Grid with ${size} rows and ${size} columns. Agent row ${Math.floor(current / size) + 1}, column ${current % size + 1}.`}>
      {Array.from({ length: states }, (_, index) => {
        const type = cell(environment, index);
        const weights = policy?.q.slice(index * directions.length, (index + 1) * directions.length);
        const arrow = weights?.some(Boolean) ? arrows[weights.indexOf(Math.max(...weights))] : '';
        return <span key={index} aria-hidden="true" className={`${type}${traveled.has(index) ? ' path' : ''}`}>{index === current ? '●' : type === 'goal' ? '★' : type === 'penalty' ? '−' : type === 'wall' ? '' : arrow}</span>;
      })}
    </div>
    {path.length > 0 && position === path.length - 1 && <p role="status">{current === goal ? `Goal reached in ${position} steps.` : 'The policy stopped in a loop.'}</p>}
    {history.length > 0 && <MetricsChart series={[{ label: 'Reward', color: '--accent', values: history.map(item => item.reward) }]} label="Reward per episode" />}
  </div></Modal>;
}
