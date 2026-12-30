"""Run under Xvfb on Ubuntu with the same package layout as the browser download."""
import copy
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0,str(Path('linux/forge3').resolve()))
import numpy as np
from PIL import Image
from learner import Brain
from vision import Vision, validate


def fixture(method='q'):
    return validate(dict(format='forge-vision-1',profile='lite',layout='steer',method=method,
        restart=False,gpu=False,regions=[
            dict(role='bar',x=0,y=0,w=.5,h=1,color=[255,0,0],weight=2,threshold=.65),
            dict(role='end',x=.5,y=0,w=.5,h=1,color=[0,255,0],weight=-3,threshold=.65)]))


def observations():
    s=fixture()
    v=Vision(s)
    frame=Image.new('RGB',(200,120))
    x,r,d=v.inspect(frame)
    assert len(x)==104 and r==0 and not d
    frame.paste('red',(0,0,100,120))
    frame.paste((0,255,0),(100,0,200,120))
    assert v.inspect(frame)[1:]==(2,False)
    assert v.inspect(frame)[1:]==(-3,True)
    assert v.inspect(frame)[1:]==(0,True)
    s['regions'][0]['x']=.9
    try:
        validate(s)
        raise AssertionError('invalid bounds')
    except ValueError:
        pass
    print('Observation and terminal checks passed')


def methods(names):
    for method in names:
        cfg=fixture(method)
        agent=Brain(cfg)
        rng=np.random.default_rng(23)
        x=rng.random(agent.dim,dtype=np.float32)
        before=copy.deepcopy(agent.deep.dump()) if agent.deep else None
        for _ in range(3):
            agent.demonstrate(x,1)
        if method=='imitate':
            assert agent.act(x,False)[0]==1
        for i in range(96):
            a,f=agent.act(x,True)
            assert 0<=a<agent.n and 0<=f<=1
            y=rng.random(agent.dim,dtype=np.float32)
            agent.update(x,a,1 if a==1 else -.2,y,i%12==11,f)
            x=y
        assert agent.rounds==8
        if agent.deep:
            assert agent.deep.updates>0 and agent.deep.dump()!=before
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'weights.json'
            agent.save(path)
            other=Brain.load(cfg,path)
            assert other.act(x,False)==agent.act(x,False)
            path.write_text('{"format":"bad"}')
            try:
                Brain.load(cfg,path)
                raise AssertionError('bad format accepted')
            except ValueError:
                pass
        print(method,'passed')


def display_checks():
    from Xlib import X, display
    from Xlib.ext import xtest
    from desktop import Target
    d=display.Display()
    root=d.screen().root
    events=X.KeyPressMask|X.KeyReleaseMask|X.ButtonPressMask|X.ButtonReleaseMask
    def make(x):
        w=root.create_window(x,10,180,100,0,d.screen().root_depth,X.InputOutput,X.CopyFromParent,
                             background_pixel=0xff0000,event_mask=events)
        w.map()
        w.set_input_focus(X.RevertToParent,X.CurrentTime)
        d.sync()
        return w
    w=make(10)
    target=Target.connect(['Left','Right'])
    assert target.capture().getpixel((50,50))==(255,0,0)
    target.act(1)
    target.release()
    target.restart(dict(x=.25,y=.25,w=.5,h=.5))
    target.d.sync()
    d.sync()
    assert d.pending_events()>=4
    assert [d.next_event().type for _ in range(4)]==[X.KeyPress,X.KeyRelease,X.ButtonPress,X.ButtonRelease]
    xtest.fake_input(d,X.KeyPress,target.stop_code)
    xtest.fake_input(d,X.KeyRelease,target.stop_code)
    d.sync()
    try:
        target.check()
        raise AssertionError('F8 ignored')
    except ValueError as exc:
        assert 'F8' in str(exc)
    target.act(2)
    w2=make(280)
    try:
        target.act(1)
        raise AssertionError('focus loss ignored')
    except ValueError:
        pass
    target.close()
    d.sync()
    pending=[d.next_event() for _ in range(d.pending_events())]
    delivered=[(e.type,e.window.id) for e in pending if e.type in (X.KeyPress,X.KeyRelease) and e.send_event]
    assert delivered==[(X.KeyPress,w.id),(X.KeyRelease,w.id)], delivered
    w.destroy()
    w2.destroy()
    d.close()
    print('Focused capture, input, F8, restart and release passed')


def isolated():
    import subprocess
    env=dict(os.environ,FORGE_GUI_DISPLAY=os.environ['DISPLAY'],FORGE_GUI_AUTH=os.environ['XAUTHORITY'])
    subprocess.run(['xvfb-run','-a',sys.executable,__file__,'inner'],env=env,check=True,timeout=25)
    print('Isolated desktop training passed')


def inner():
    import tkinter as tk
    import subprocess
    import time
    from forge import Trainer
    child=subprocess.Popen([sys.executable,'linux/forge3/practice.py'])
    try:
        auth=os.environ['XAUTHORITY']
        os.environ['XAUTHORITY']=os.environ['FORGE_GUI_AUTH']
        root=tk.Tk(screenName=os.environ['FORGE_GUI_DISPLAY'])
        os.environ['XAUTHORITY']=auth
        app=Trainer(root,True,True)
        root.update()
        root.focus_force()
        root.update()
        time.sleep(.55)
        app.mode='Preview'
        app.begin(app.ticket)
        assert app.selected,app.status['text']
        app.mode='Teach'
        app.brain=Brain(app.cfg)
        app.begin(app.ticket)
        assert app.running,app.status['text']
        app.key=2
        for _ in range(12):
            root.update()
            time.sleep(.045)
        assert app.brain.demonstrations>1,app.status['text']
        assert app.vision.stats.get('player',0)>0
        x,_,_=app.vision.inspect(app.target.capture())
        assert x[-6]>.55, ('No movement',x[-6:])
        app.stop()
        root.destroy()
    finally:
        child.terminate()
        child.wait()


if __name__=='__main__':
    if sys.argv[-1]=='inner':
        inner()
    elif sys.argv[-1]=='deep':
        methods(['dqn','ppo','sac'])
    else:
        observations()
        methods(['auto','q','evolution','imitate'])
        display_checks()
        isolated()
