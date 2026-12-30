import {period,type Sim} from './challenges';

export function paint(c:CanvasRenderingContext2D, s:Sim, sensors:boolean) {
  const {kind:k,p,target,t}=s;
  const elapsed=t%period(k), phase=s.done?1:elapsed/period(k);
  const x=50+p*6, gx=50+6*target;
  function box(x:number,y:number,w:number,h:number,color:string,r=0) {
    c.fillStyle=color;c.beginPath();c.roundRect(x,y,w,h,r);c.fill();
  }
  function ball(x:number,y:number,r:number,color:string) {
    c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill();
  }
  function line(x:number,y:number,x2:number,y2:number,color:string,w=2){
    c.beginPath();c.moveTo(x,y);c.lineTo(x2,y2);c.strokeStyle=color;c.lineWidth=w;c.stroke();
  }
  function poly(points:number[][],color:string) {
    c.fillStyle=color;c.beginPath();for(const [x,y] of points)c.lineTo(x,y);c.closePath();c.fill();
  }
  const mint='#91ffcf',gold='#ffb956',red='#ff6e65',white='#fff3da';
  const g=c.createLinearGradient(0,0,0,380);
  g.addColorStop(0,k==='goal'?'#15362b':'#101632');
  g.addColorStop(1,k==='flight'?'#d5826c':k==='goal'?'#2e905f':'#313860');
  c.fillStyle=g;c.fillRect(0,0,700,380);
  for(let i=0;i<126;i++)ball((i*839+14000-t*2)%700,i*i*13%375,i%3?.9:1.6,'#c1e5ff60');
  if(k==='flight') {
    ball(502,115,60,'#ffca9266');ball(502,115,40,'#ffda9f');
    for(let i=0;i<16;i++){
      const left=(i*91+1400-5*t)%850-110;
      poly([[left,380],[left+64,254+Math.sin(i)*50],[left+170,380]],'#30295388');
    }
    const cy=330-p*2.8, gate=330-target*2.8, edge=123+500*(1-phase);
    c.lineWidth=6;c.strokeStyle=mint;c.beginPath();c.ellipse(edge,gate,21,39,0,0,Math.PI*2);c.stroke();
    if(sensors)line(122,cy,edge,gate,'#a3fff0a1');
    c.save();c.translate(118,cy);c.rotate(-s.v/14);
    poly([[-86,0],[-17,-4],[-16,4]],'#ffcc716e');
    poly([[-30,-21],[37,0],[-25,14],[-12,0]],white);
    poly([[-25,14],[37,0],[-8,20]],gold);c.restore();
  } else if(k==='jump'){
    for(let i=0;i<14;i++){
      const x=i*57-10,h=100+(i*31)%124;
      box(x,310-h,54,h,'#192139');
      for(let j=0;j<4;j++)box(x+7,318-h+12*j,34,5,'#ffae4640');
    }
    box(0,305,700,75,'#121f30');line(0,305,700,305,mint,4);
    for(let i=0;i<13;i++)line(i*65-t*16%65,316,i*65-22-t*16%65,350,'#385467',9);
    const y=303-p*6, block=137+43*(target-elapsed);
    box(block-21,245,42,60,red,4);
    for(let i=0;i<3;i++)line(block-15,251+i*15,block+12,264+i*15,'#8b3540',6);
    box(118,y-42,37,34,'#fcd47e',7);box(130,y-35,28,10,'#192535',4);
    for(const dx of [121,143])box(dx,y-10,10,10,white);
    if(sensors)line(137,y-44,block,241,mint);
  }else if(k==='park'){
    box(20,15,660,350,'#273444',12);
    for(let i=0;i<12;i++)line(40+i*55,22,40+i*55,112,'#f5efb97c',3);
    box(gx-49,32,98,96,'#107761',6);
    for(const j of [-49,49])line(gx+j,34,gx+j,132,mint,4);
    line(gx-49,34,gx+49,34,mint,4);
    const y=306-phase*222;
    if(sensors)line(x,y,gx,78,'#9ef7c899');
    c.save();c.translate(x,y);c.rotate(s.v*.09);
    box(-22,-34,44,72,'#111725',9);box(-19,-37,38,70,gold,9);box(-15,-18,30,38,'#1e3346',6);
    box(-15,-6,30,18,'#ffe3a1',3);box(-15,-33,30,5,white,2);c.restore();
  }else if(k==='goal'){
    for(let i=0;i<10;i+=2)box(i*70,0,70,380,'#ffffff09');
    box(46,281,608,75,'#132f3f77');
    for(let i=0;i<=30;i++)line(50+i*20,280,50+i*20,356,'#baffe850',1);
    for(let i=0;i<6;i++)line(50,280+i*15,650,280+i*15,'#baffe850',1);
    for(const p of [50,650])line(p,278,p,358,white,5);
    line(50,279,650,279,white,4);
    const bx=50+6*(s.from*(1-phase)+target*phase);
    if(sensors)line(bx,46+phase*218,gx,278,'#fff9b1a3');
    box(x-65,264,130,15,gold,6);box(x-22,255,44,35,gold,6);
    ball(x,260,13,'#282739');ball(bx,46+218*phase,15,white);ball(bx,46+218*phase,6,'#303343');
  }else if(k==='evade'){
    for(const j of [44,656])line(j,0,j,380,'#7ad4ff66',4);
    const y=28+phase*270;
    if(sensors)box(gx-102,y,204,317-y,'#ff584731');
    for(let i=0;i<8;i++)line(gx,y,gx+36*Math.cos(i*.785),y+36*Math.sin(i*.785),red,6);
    ball(gx,y,27,'#9b3843');ball(gx,y,16,red);
    poly([[x-32,330],[x,276],[x+32,330],[x,318]],mint);
    poly([[x-9,321],[x,350],[x+9,321]],gold);
  }else{
    // Perspective projection from a moving camera. World z increases away from the viewer.
    const project=(u:number,h:number,z:number)=>[350+300*(u-p)/z,110+300*(34-h)/z];
    const segment=(a:number[],b:number[],color:string)=>line(a[0],a[1],b[0],b[1],color);
    poly([project(0,0,40),project(100,0,40),project(100,0,500),project(0,0,500)],'#192839');
    for(let i=0;i<=10;i++)segment(project(i*10,0,40),project(i*10,0,500),'#54dffb77');
    for(let i=0;i<16;i++){
      const z=40+28*(i+1-(phase*6)%1);
      segment(project(0,0,z),project(100,0,z),'#6654b9');
    }
    const z=43+197*(1-phase);
    for(const [a,b] of [[0,target-12],[target+12,100]]){
      poly([project(a,0,z),project(a,48,z),project(b,48,z),project(b,0,z)],'#cd5657');
      poly([project(a,48,z),project(a,48,z+18),project(b,48,z+18),project(b,48,z)],'#ffb66f');
      for(const u of [a,b])segment(project(u,0,z),project(u,48,z),white);
    }
    if(sensors)segment([350,340],project(target,0,z),mint);
    poly([[306,365],[350,320],[394,365],[350,352]],mint);
  }
}
