"""Offline X11 practice target. Press the arrow keys to catch light cells."""
import tkinter as tk
from random import Random

root=tk.Tk()
root.title('Signal Catch · Forge practice')
canvas=tk.Canvas(root,width=640,height=360,highlightthickness=0,bg='#12233a')
canvas.pack()
rng=Random(42)
x,y,goal,held,score=320,40,370,0,10


def key(e):
    global held
    if e.keysym in ('Left','Right'):
        held = (-1 if e.keysym=='Left' else 1) if e.type==tk.EventType.KeyPress else 0


def draw():
    global x,y,score,goal
    x=max(48,min(592,x+held*7))
    y+=4
    if y>297:
        score=max(0,min(20,score+(1 if abs(goal-x)<58 else -1)))
        y=58
        goal=rng.randrange(60,580)
    canvas.delete('all')
    canvas.create_rectangle(32,18,432,36,fill='#38526d',outline='')
    canvas.create_rectangle(32,18,32+20*score,36,fill='#44dfa6',outline='')
    canvas.create_text(563,28,text=str(score),font=('Sans',20),fill='white')
    canvas.create_oval(goal-17,y-17,goal+17,y+17,fill='#ffd057',outline='')
    canvas.create_rectangle(x-48,302,x+48,320,fill='#ad94f4',outline='')
    canvas.create_text(320,341,text='SIGNAL CATCH    /    LEFT + RIGHT',fill='white')
    root.after(33,draw)


root.bind('<KeyPress>',key)
root.bind('<KeyRelease>',key)
root.bind('<FocusOut>',lambda e:globals().update(held=0))
root.after(100,canvas.focus_set)
draw()
root.mainloop()
