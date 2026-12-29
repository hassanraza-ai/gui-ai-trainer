import { Flag, Gem, ShieldAlert, Orbit, BrickWall, MapPin } from 'lucide-react';
import { actions, type Frame, type Game, type Course } from './world';

function Sky({ f }: { f: Frame }) {
  const y = 236 - 13 * Math.max(0, Math.min(16, f.p));
  const target = 236 - 13 * f.target;
  const x = 112 + (5 - f.tick % 5) * 67;
  return <svg viewBox="0 0 520 264" role="img" aria-label={'Glider altitude ' + f.p + ', beacon height ' + f.target}>
    <defs>
      <linearGradient id="gl-sky" x2="0" y2="1"><stop stopColor="#162353"/><stop offset=".64" stopColor="#795591"/><stop offset="1" stopColor="#ffab80"/></linearGradient>
      <linearGradient id="gl-sun" x2="0" y2="1"><stop stopColor="#fff7b1"/><stop offset="1" stopColor="#ff8670"/></linearGradient>
    </defs>
    <rect width="520" height="264" fill="url(#gl-sky)"/>
    <circle cx="364" cy="115" r="78" fill="#ffad83" opacity=".1"/><circle cx="364" cy="115" r="54" fill="url(#gl-sun)"/>
    {Array.from({length: 35}, (_, i) => <circle key={i} cx={(i*181 + 520 - f.tick * 2)%520} cy={i*53%133} r={i%4 ? 1 : 1.8} fill="#fff6d7" opacity=".65"/>)}
    <path d="M0 176L65 138 108 169 168 144 260 178 326 135 367 160 438 116 520 151V264H0Z" fill="#67487f"/>
    <path d="M0 185L89 164 148 195 242 169 331 196 451 144 520 170V264H0Z" fill="#433866"/>
    <path d="M0 208L115 232 222 205 318 221 459 193 520 213V264H0Z" fill="#242445"/>
    <path d="M0 238L153 253 295 234 398 250 520 220V264H0Z" fill="#101b36"/>
    <path d={'M112 '+target+' H'+x} stroke="#a4ffe1" strokeDasharray="4 7" opacity=".75"/>
    <g transform={'translate('+x+' '+target+')'} fill="none" stroke="#88ffdc">
      <ellipse rx="19" ry="43" strokeWidth="11" opacity=".19"/><ellipse rx="19" ry="43" strokeWidth="3"/>
      <path d="M-6 0L0 -7 6 0 0 7Z" fill="#ceffda"/><path d="M0 -56v7M0 49v7M-30 0h5M25 0h5" strokeWidth="2"/>
    </g>
    <g className="gl-vehicle" style={{ transform: 'translate(112px,'+y+'px) rotate('+(-f.speed*10)+'deg)' }}>
      <path d="M-100 0H-22M-67 7H-31M-60 -5H-34" stroke="#fff0aa" strokeWidth="2" opacity=".65"/>
      <path d="M-33 -16L37 0 -23 8 -11 -1Z" fill="#fff2ca"/><path d="M-23 8L37 0 -12 18Z" fill="#ff925c"/>
      <path d="M-11 -1L37 0 -23 8Z" fill="#be4c53"/>
    </g>
  </svg>;
}

function Road({ f }: { f: Frame }) {
  const cx = 260 + (f.target - 6) * 43;
  const car = 260 + (f.p - 6) * 43;
  return <svg viewBox="0 0 520 264" role="img" aria-label={'Car lane ' + f.p + ', road center ' + f.target}>
    <rect width="520" height="264" fill="#103733"/>
    {Array.from({length: 48}, (_, i) => {
      const x = i*113%520, y = ((i*41+f.tick*16)%310)-26;
      return <g key={i} transform={'translate('+x+' '+y+')'}><circle cy="4" r="14" fill="#092a2b"/>
        <path d="M0 -18L13 10H-13Z" fill={i%2?'#1f6250':'#328362'}/><path d="M0 -18V10H-13Z" fill="#86cd7d" opacity=".32"/></g>;
    })}
    <g className="gl-vehicle" style={{transform: 'translateX('+cx+'px)'}}>
      <rect x="-119" width="238" height="264" fill="#eee9c8"/>
      {[-114,114].map(x => <path key={x} d={'M'+x+' 0V264'} stroke="#eb674d" strokeWidth="10" strokeDasharray="18 18" strokeDashoffset={-f.tick*12}/>)}
      <rect x="-109" width="218" height="264" fill="#30384a"/>
      {[-100,100].map(x => <path key={x} d={'M'+x+' 0V264'} stroke="#e6e6de" strokeWidth="2"/>)}
      <path d="M0 0V264" stroke="#fee294" strokeWidth="4" strokeDasharray="21 18" strokeDashoffset={-f.tick*12}/>
      <path d="M-18 50L0 36 18 50M-18 63L0 49 18 63" stroke="#a4ffdb" fill="none" strokeWidth="4"/>
    </g>
    <g className="gl-vehicle" style={{transform:'translate('+car+'px,185px) rotate('+((f.last<0?0:f.last-1)*12)+'deg)'}}>
      <rect x="-21" y="-31" width="42" height="69" rx="12" fill="#101423"/>
      <rect x="-18" y="-35" width="36" height="68" rx="9" fill="#ff9846"/>
      <path d="M-4 -35V33H4V-35Z" fill="#ffe8aa"/><path d="M-14 -20H14L11 -6H-11ZM-12 10H12L14 21H-14Z" fill="#242745"/>
      <path d="M-14 -31H-7M7 -31H14" stroke="#fff7c6" strokeWidth="4"/><path d="M-17 28H-7M7 28H17" stroke="#dc3e39" strokeWidth="5"/>
    </g>
  </svg>;
}

export const brushes = { '.': 'Empty', '#': 'Wall', '!': 'Hazard', S: 'Start', G: 'Finish' };
export type Brush = keyof typeof brushes;
export function paint(g: Course, i: number, brush: Brush): Course {
  const tiles = g.tiles.split('');
  if (brush === 'S' || brush === 'G') {
    const old = tiles.indexOf(brush);
    if (old >= 0) tiles[old] = '.';
  }
  tiles[i] = brush;
  return { kind: 'course', tiles: tiles.join('') };
}

export function Arena({ game, f, onPaint }: { game: Game; f: Frame; onPaint?: (i: number) => void }) {
  if (game.kind === 'sky') return <Sky f={f}/>;
  if (game.kind === 'road') return <Road f={f}/>;
  if (game.kind === 'course') return <div className="gl-grid">{Array.from(game.tiles, (tile, i) => {
    const Icon = i === f.p && !onPaint ? Orbit : tile === 'G' ? Flag : tile === 'S' ? MapPin :
      tile === '!' ? ShieldAlert : tile === '#' ? BrickWall : undefined;
    return <button key={i} data-tile={tile} disabled={!onPaint} onClick={() => onPaint?.(i)}
      aria-label={'Tile '+i+' '+brushes[tile as Brush]+(i===f.p?' agent':'')}>{Icon && <Icon size={19}/>}</button>;
  })}</div>;
  const state = game.states[f.p];
  return <div className="gl-state"><Gem size={32}/><small>Current state</small><h2>{state.name}</h2>
    {actions(game).map((a, i) => {
      const [n, reward, end] = state.moves[i];
      return <div key={a}><b>{a}</b> → {game.states[n].name} · {reward>0?'+':''}{reward} · {end}</div>;
    })}
  </div>;
}

export function Curve({ points }: { points: number[] }) {
  if (!points.length) return null;
  const min = Math.min(...points), max = Math.max(...points);
  const path = points.map((v,i) => (i ? 'L' : 'M')+(i*100/Math.max(1,points.length-1))+' '+(max===min ? 15 : 28-26*(v-min)/(max-min))).join(' ');
  return <svg className="gl-curve" viewBox="0 0 100 30" preserveAspectRatio="none" role="img"
    aria-label={'Average training reward by batch, from '+points[0].toFixed(1)+' to '+points.at(-1)!.toFixed(1)}>
    <path d={path+' V30 H0Z'} fill="currentColor" opacity=".1"/>
    <path d={path} stroke="currentColor" strokeWidth="2" vectorEffect="non-scaling-stroke" fill="none"/>
  </svg>;
}
