import { brick, count, heading, node, target, track, type Match, type Sport } from './engine';

type Ctx = CanvasRenderingContext2D;
function box(c:Ctx,x:number,y:number,w:number,h:number,color:string,r=0) {
  c.fillStyle=color;
  c.beginPath();
  c.roundRect(x,y,w,h,r);
  c.fill();
}
function line(c:Ctx,x:number,y:number,a:number,b:number,color:string,width=1) {
  c.strokeStyle=color; c.lineWidth=width;
  c.beginPath(); c.moveTo(x,y); c.lineTo(a,b); c.stroke();
}
function circle(c:Ctx,x:number,y:number,r:number,color:string) {
  c.fillStyle=color; c.beginPath(); c.arc(x,y,r,0,2*Math.PI); c.fill();
}
function label(c:Ctx,text:string,x:number,y:number,size:number,color:string) {
  c.fillStyle=color; c.font='bold '+size+'px monospace'; c.textAlign='center';
  c.fillText(text,x,y);
}
const mint='#8fffd6', amber='#ffb061';
function base(c:Ctx,game:Sport) {
  const car=game==='circuit';
  const bg=c.createRadialGradient(400,220,10,400,220,480);
  bg.addColorStop(0,car?'#193e40':'#211f4c');bg.addColorStop(1,car?'#08171e':'#080f20');
  c.fillStyle=bg;c.fillRect(0,0,800,450);
  for(let x=0;x<=800;x+=25)line(c,x,0,x,450,'#ffffff09');
  for(let y=0;y<=450;y+=25)line(c,0,y,800,y,'#ffffff09');
  if(car) {
    for(let i=1;i<460;i++) {
      const x=i*107%797,y=(i*i*137)%449;
      if(x>236&&x<565&&y>145&&y<280) continue;
      const r=3+i%9;
      circle(c,x+4,y+6,r+1,'#081e22');
      circle(c,x,y,r,i%3?'#19413a':'#24604e');
      circle(c,x-2,y-3,r*.6,'#4c947045');
    }
    c.save(); c.lineJoin='round';
    c.beginPath();track.forEach(({x,y},i)=>i===0?c.moveTo(x,y):c.lineTo(x,y));c.closePath();
    const stroke=(width:number,color:string,dash:number[]=[])=>{
      c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();
    };
    stroke(94,'#07161980');stroke(84,'#597168');stroke(81,'#193535');stroke(73,'#fce7ca');
    stroke(73,'#f96749',[14,14]);stroke(64,'#142630');stroke(60,'#899199');stroke(58,'#313c48');
    stroke(34,'#2c3540');stroke(28,'#34404c');stroke(1.5,'#aababf70',[10,12]);
    c.restore();
    for(let i=4;i<count;i+=16) {
      const p=node(i);
      c.save();c.translate(p.x,p.y);c.rotate(heading(i));
      for(const x of [-4,2]) {
        line(c,x-2,-5,x+2,0,'#a6fbe0',2);line(c,x-2,5,x+2,0,'#a6fbe0',2);
      }
      c.restore();
    }
    for(const x of [283,487]) {
      for(let i=0;i<5;i++)box(c,x+i*7,158,4,13,'#89ffce55',1);
    }
    label(c,'APEX   //   02',400,170,19,'#91e6c7');
    for(let i=0;i<8;i++) {
      box(c,35+31*i,31,26,17,'#122329',3);box(c,35+31*i,28,26,16,'#556570',3);
      box(c,38+31*i,30,20,3,'#b7c5c8',1);box(c,39+31*i,36,18,5,'#304153');
    }
  } else {
    box(c,35,25,730,411,'#04091977',12);
    for(const x of [34,757]) {
      box(c,x,24,9,410,'#414966',4);
      for(let y=32;y<426;y+=36)box(c,x+2,y,5,25,'#78cff8',2);
    }
    box(c,36,25,726,6,'#7e98c5',3);
    for(let i=0;i<100;i++)circle(c,i*119%800,i*i*17%450,i%3?.7:1.3,'#f7f9ff46');
    label(c,'R  E  A  C  T  O  R',400,254,26,'#b7b3f12a');
    line(c,48,413,752,413,'#fe758888',2);
  }
}
function race(c:Ctx,m:Match,sensors:boolean) {
  const origin=(m.index-m.progress+4*count)%count;
  c.save();c.translate(node(origin).x,node(origin).y);c.rotate(heading(origin));
  for(let i=0;i<12;i++)for(let j=0;j<2;j++)box(c,j*5-5,i*5-30,5,5,(i+j)%2?'#dce6ed':'#10141f');
  c.restore();
  label(c,m.won?'FINISH':m.done?'OFF TRACK':'LAP 0'+(1+Math.min(1,Math.floor(m.score/count)))+' / 02',400,213,26,'#f3f7eb');
  box(c,318,229,164,5,'#5e898677',3);box(c,318,229,164*(m.score/320),5,mint,3);
  label(c,Math.round(100*m.score/320)+'%   ·   '+(m.ticks/45).toFixed(1)+' s',400,259,16,'#b6d0d0');
  if(sensors) {
    const goal=node(m.index+5);
    line(c,m.x,m.y,goal.x,goal.y,mint,2);
    circle(c,goal.x,goal.y,6,'#9ffad744');circle(c,goal.x,goal.y,3,mint);
    line(c,m.x,m.y,node(m.index).x,node(m.index).y,amber,1.5);
  }
  c.save();
  c.translate(m.x,m.y);c.rotate(m.angle);
  const beam=c.createLinearGradient(10,0,72,0);
  beam.addColorStop(0,'#fff6b671');beam.addColorStop(1,'#fff6b600');
  c.fillStyle=beam;c.beginPath();c.moveTo(10,-7);c.lineTo(75,-23);c.lineTo(75,23);c.lineTo(10,7);c.fill();
  box(c,-15,-8,33,19,'#10141dcc',5);
  for(const x of [-10,7])for(const y of [-10,6])box(c,x-3,y,7,5,'#080e15',1);
  box(c,-15,-8,31,16,'#fa7628',5);box(c,-13,-6,27,12,'#ffae47',3);
  box(c,-12,-1.5,27,3,'#fff4de');box(c,-6,-6,13,12,'#101e31',3);
  box(c,-5,-5,6,10,'#344a63',2);box(c,-16,-10,3,20,'#0f1823',1);
  for (const y of [-6,3]) {box(c,13,y,3,3,'#fffdd2');box(c,-15,y,3,3,'#ff3659');}
  c.restore();
}
function reactor(c:Ctx,m:Match,sensors:boolean) {
  const colors=['#ff716f','#ffad54','#b496ff','#67b5ff','#43dfc1'];
  m.tiles.forEach((life,i)=>{
    if(!life)return;
    const p=brick(i),color=colors[Math.floor(i/12)];
    box(c,p.x-25,p.y-7,50,20,color+'77',4);
    box(c,p.x-25,p.y-10,50,19,color,4);
    box(c,p.x-21,p.y-8,42,2,'#fffcfa90',1);
    if(life>1)box(c,p.x-18,p.y-3,36,8,'#5c2845',2);
  });
  const aim=target(m);
  if(sensors && m.vy>0) {
    c.save();c.setLineDash([6,6]);
    const edge=m.vx>0?754:46;
    const wallY=m.y+(edge-m.x)/m.vx*m.vy;
    if(wallY>m.y&&wallY<391) {
      line(c,m.x,m.y,edge,wallY,'#99cbff88',2);
      line(c,edge,wallY,aim,391,'#99cbff88',2);
    } else line(c,m.x,m.y,aim,391,'#99cbff88',2);
    c.restore();circle(c,aim,391,5,amber);
  }
  for(let i=6;i>0;i--)circle(c,m.x-i*m.vx,m.y-i*m.vy,7-i,'#baceff65');
  circle(c,m.x,m.y,13,'#9feaff44');circle(c,m.x,m.y,7,'#fff');
  box(c,m.pad-52,398,104,13,'#41bbd5',6);box(c,m.pad-46,398,92,8,'#d6fff6',4);
  label(c,'RETURNS  '+m.hits,127,327,16,'#afcee4');label(c,'CHAIN  ×'+Math.max(1,Math.min(5,m.streak)),669,327,16,'#afcee4');
}

export function renderer(canvas:HTMLCanvasElement,game:Sport) {
  const layer=document.createElement('canvas');
  layer.width=800;layer.height=450;
  base(layer.getContext('2d')!,game);
  const c=canvas.getContext('2d')!;
  return (m:Match,sensors:boolean)=>{
    c.drawImage(layer,0,0);
    if(game==='circuit')race(c,m,sensors);
    else reactor(c,m,sensors);
  };
}
