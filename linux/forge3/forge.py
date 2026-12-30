"""Forge 3.0 Linux companion. No server or privileges required."""
import json
import os
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog

from PIL import ImageTk
from desktop import Target
from learner import Brain
from vision import KEYS, Vision, data_file, validate


def practice_setup():
    return validate(dict(format='forge-vision-1', profile='lite', layout='steer', method='auto',
                         restart=False,gpu=False,regions=[
        dict(role='bar',x=.05,y=.05,w=.625,h=.05,color=[68,223,166],threshold=.65,weight=10),
        dict(role='player',x=0,y=.82,w=1,h=.09,color=[173,148,244],threshold=.65,weight=1),
        dict(role='goal',x=0,y=.12,w=1,h=.78,color=[255,208,87],threshold=.65,weight=1)]))


class Trainer:
    def __init__(self,root,private=False,practice=False):
        self.root,self.private=root,private
        self.target=self.brain=self.selected=None
        self.mode=''
        self.ticket=0
        self.key=0
        self.running=False
        self.idle_child=None
        root.title('Forge 3.0 · Linux trainer')
        root.geometry('760x650')
        root.minsize(520,480)
        root.configure(bg='#131b25')
        wrap=tk.Frame(root,bg='#131b25',padx=14,pady=10)
        wrap.pack(expand=True,fill='both')
        def label(text,color='#ecf2fa'):
            v=tk.Label(wrap,text=text,bg='#131b25',fg=color,justify='left',anchor='w',wraplength=645)
            v.pack(fill='x',pady=3)
            return v
        label('FORGE   /   VISION TRAINER                             F8  •  EMERGENCY STOP','#ffc17c')
        self.settings=label('')
        def buttons(options):
            row=tk.Frame(wrap,bg='#131b25')
            row.pack(fill='x',pady=4)
            for title,fn in options:
                ttk.Button(row,text=title,command=fn).pack(side='left',padx=2,expand=True,fill='x')
        buttons([('Open setup',self.open_setup),('Practice setup',self.practice),('Pick game',lambda:self.arm('Preview')),
                 ('Load AI',self.load),('Save AI',self.save)])
        self.screen=tk.Label(wrap,bg='#07101c',fg='#c2dfef',text='Select Pick game to preview the target')
        self.screen.pack(fill='both',expand=True,pady=6)
        buttons([(name,lambda m=name:self.arm(m)) for name in ('Teach','Learn','AI plays')]+[('STOP',self.stop)])
        self.status=label('','#a3f2c8')
        self.meter=label('No active controls')
        self.help=label(('Isolated X11 game · Keep this trainer focused. Use mapped keys here to demonstrate.' if private else
            'Press Pick game, then focus the game within 3 seconds. Repeat the focus step after choosing a mode.')+
            '  F8 stops. Save your AI before changing setups.','#bacada')
        root.bind('<F8>',lambda e:self.stop())
        if private:
            root.bind('<KeyPress>',self.onkey,add='+')
            root.bind('<KeyRelease>',self.onkey,add='+')
            root.bind('<FocusOut>',lambda e:root.after_idle(self.guard))
        if practice or not Path('vision.json').exists():
            self.configure(practice_setup())
        else:
            try:
                self.configure(validate(data_file('vision.json')))
            except Exception as err:
                self.configure(practice_setup())
                self.status.config(text='Invalid setup. Practice selected. '+str(err))
        if private:
            root.after(1200,lambda:self.arm('Preview') if self.ticket==1 and root.focus_displayof() else None)

    def configure(self,cfg):
        self.stop()
        self.cfg=cfg
        self.brain=None
        self.selected=None
        self.keys=KEYS[cfg['layout']]
        self.vision=Vision(cfg)
        self.settings.config(text='  ·  '.join([cfg['profile'],cfg['method'],' / '.join(self.keys),
                             ', '.join(self.vision.regions) or 'No reward regions']))
        warning='   Install tesseract-ocr to read scores.' if 'score' in self.vision.regions and not self.vision.has_ocr else ''
        self.status.config(text='Ready. Pick a game first.'+warning)

    def practice(self):
        self.configure(practice_setup())
        if not self.private and (not self.idle_child or self.idle_child.poll() is not None):
            self.idle_child=subprocess.Popen([sys.executable,'practice.py'])

    def onkey(self,e):
        if e.keysym=='F8':
            self.stop()
        if self.running and self.mode=='Teach' and e.keysym in self.keys:
            self.key=self.keys.index(e.keysym)+1 if e.type==tk.EventType.KeyPress else 0
            return 'break'

    def guard(self):
        if self.private and self.running and self.root.focus_displayof() is None:
            self.stop('Trainer lost focus')

    def stop(self,reason='Stopped · inputs released'):
        self.running=False
        self.key=0
        self.ticket+=1
        if self.target:
            try:
                self.target.close()
            except Exception:
                reason='Target closed'
            self.target=None
        if self.brain:
            self.brain.interrupt()
        self.status.config(text=reason)

    def open_setup(self):
        self.stop()
        f=filedialog.askopenfilename(filetypes=[('Vision setup','*.json')])
        if f:
            try:
                self.configure(validate(data_file(f)))
            except Exception as err:
                self.status.config(text='Setup rejected · '+str(err))

    def load(self):
        self.stop()
        f=filedialog.askopenfilename(filetypes=[('Linux policy','*.json')])
        if f:
            try:
                self.brain=Brain.load(self.cfg,f)
                self.status.config(text='AI restored · '+str(self.brain.samples)+' training samples')
            except Exception as err:
                self.status.config(text='Could not restore · '+str(err))

    def save(self):
        self.stop()
        if not self.brain:
            self.status.config(text='Train or demonstrate first.')
            return
        f=filedialog.asksaveasfilename(initialfile='linux-agent.json',defaultextension='.json')
        if f:
            try:
                self.brain.save(f)
                self.status.config(text='Saved '+Path(f).name)
            except Exception as err:
                self.status.config(text=str(err))

    def arm(self,mode):
        self.stop()
        if mode!='Preview' and self.selected is None:
            self.status.config(text='Pick game first to verify the target.')
            return
        if mode!='Preview' and self.brain is None:
            try:
                self.brain=Brain(self.cfg)
            except Exception as err:
                self.status.config(text=str(err))
                return
        if mode=='Learn' and self.brain.method=='imitate':
            self.status.config(text='Imitation uses Teach, then AI plays.')
            return
        self.mode=mode
        self.status.config(text=mode+(' · Starting isolated game in 1 second' if self.private else ' · Focus the selected game within 3 seconds'))
        ticket=self.ticket
        self.root.after(1000 if self.private else 3000,lambda:self.begin(ticket))

    def show(self,frame):
        img=frame.copy()
        img.thumbnail((max(240,self.root.winfo_width()-50),max(150,self.root.winfo_height()-280)))
        self.bitmap=ImageTk.PhotoImage(img)
        self.screen.config(image=self.bitmap,text='')

    def begin(self,ticket):
        if ticket!=self.ticket:
            return
        try:
            if self.private and self.root.focus_displayof() is None:
                raise ValueError('Focus trainer and try again')
            self.target=Target.connect(self.keys,self.private)
            xid=self.target.window.id
            if not self.private and xid in (self.root.winfo_id(),int(self.root.wm_frame(),0)):
                raise ValueError('Focus the game, not the trainer.')
            if self.mode=='Preview':
                frame=self.target.capture()
                self.selected=xid
                self.stop('Target '+hex(xid)+' selected. Verify the preview before arming.')
                self.show(frame)
                return
            if self.selected!=xid:
                raise ValueError('Wrong window. Pick game again.')
            self.running=True
            self.vision.reset()
            self.prev=None
            self.started=self.last=time.monotonic()
            self.sample_count=0
            self.episode=0
            self.release_at=0
            self.total=0.
            self.last_restart=-100.
            self.ended=False
            self.status.config(text=f'{self.mode} · {hex(xid)} · {self.brain.method} · {self.brain.device} · F8 stops')
            self.loop(ticket)
        except Exception as err:
            self.stop(str(err))

    def loop(self,ticket):
        if ticket!=self.ticket or not self.running:
            return
        try:
            now=time.monotonic()
            if now-self.started>900 or now-self.last>2.5:
                raise ValueError('Safety timeout. Re-arm to continue.')
            self.guard()
            if not self.running:
                return
            physical=self.target.check()
            if self.release_at and now>=self.release_at:
                self.target.release()
                self.release_at=0
            if now-self.last>=1/self.vision.rate or not self.sample_count:
                self.last=now
                frame=self.target.capture()
                self.show(frame)
                if 'score' in self.vision.regions and now-self.vision.last_ocr>=1:
                    self.target.release()
                x,reward,end=self.vision.inspect(frame)
                if self.ended and end:
                    if now-self.last_restart>6:
                        raise ValueError('Restart did not clear the terminal marker.')
                    self.root.after(50,lambda:self.loop(ticket))
                    return
                if self.ended:
                    self.ended=False
                    self.vision.reset()
                    x,reward,end=self.vision.inspect(frame)
                self.episode+=1
                self.sample_count+=1
                self.total+=reward
                boundary=end or self.episode>=240
                if self.prev is not None and self.mode=='Learn':
                    old,a,fraction=self.prev
                    self.brain.update(old,a,reward,x,boundary,fraction)
                if boundary:
                    self.prev=None
                    self.episode=0
                if end:
                    self.target.release()
                    if self.mode=='Teach' or not self.cfg['restart'] or now-self.last_restart<4:
                        self.stop('Game over. Restart manually or confirm restart in setup.')
                        return
                    self.last_restart=now
                    self.target.restart(self.vision.regions['restart'])
                    self.ended=True
                    self.root.after(350,lambda:self.loop(ticket))
                    return
                if self.mode=='Teach':
                    action=self.key if self.private else physical
                    self.brain.demonstrate(x,action)
                    if self.private:
                        self.target.act(action)
                else:
                    action,fraction=self.brain.act(x,self.mode=='Learn')
                    self.target.act(action)
                    self.release_at=time.monotonic()+fraction/self.vision.rate if 0<fraction<1 else 0
                    self.prev=(x,action,fraction)
                rate=self.sample_count/max(.2,now-self.started)
                move=self.keys[action-1] if action else 'Neutral'
                self.meter.config(text=f'{move}   ·   {rate:.1f} Hz   ·   reward {reward:+.2f}   ·   total {self.total:.1f}   ·   runs {self.brain.rounds}   ·   demos {self.brain.demonstrations}')
            self.root.after(12,lambda:self.loop(ticket))
        except Exception as err:
            self.stop(str(err))


def main():
    private=sys.argv[1:2]==['--isolated']
    if not private and (os.getenv('WAYLAND_DISPLAY') or os.getenv('XDG_SESSION_TYPE')=='wayland'):
        raise SystemExit('Run bash start.sh to use an isolated game display on Wayland.')
    child=None
    practice=False
    if private:
        args=sys.argv[2:]
        practice=args[-1:]==[str(Path.cwd()/'practice.py')]
        env=dict(os.environ,XDG_SESSION_TYPE='x11',GDK_BACKEND='x11',SDL_VIDEODRIVER='x11',QT_QPA_PLATFORM='xcb')
        env.pop('WAYLAND_DISPLAY',None)
        for name in ('FORGE_GUI_AUTH','FORGE_GUI_DISPLAY'):
            env.pop(name,None)
        child=subprocess.Popen(args,env=env)
        auth=os.environ['XAUTHORITY']
        os.environ['XAUTHORITY']=os.environ['FORGE_GUI_AUTH']
        root=tk.Tk(screenName=os.environ['FORGE_GUI_DISPLAY'])
        os.environ['XAUTHORITY']=auth
    else:
        root=tk.Tk()
    app=Trainer(root,private,practice)
    def quit_app():
        app.stop()
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',quit_app)
    try:
        root.mainloop()
    finally:
        if child and child.poll() is None:
            child.terminate()


if __name__=='__main__':
    main()
