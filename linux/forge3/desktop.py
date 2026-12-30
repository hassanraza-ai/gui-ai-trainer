"""Explicit, window-targeted X11 transport. No input is sent to the root window."""
from Xlib import X, XK, display
from Xlib.protocol import event
from PIL import Image

from vision import require


class Target:
    def __init__(self, d, window, keys):
        self.d = d
        self.window = window
        self.root = d.screen().root
        require(window.id != self.root.id, 'Choose a game window.')
        self.codes = [d.keysym_to_keycode(XK.string_to_keysym(k)) for k in keys]
        self.stop_code = d.keysym_to_keycode(XK.string_to_keysym('F8'))
        self.held = 0
        require(all(self.codes) and self.stop_code, 'Unsupported keyboard layout.')
        window.grab_key(self.stop_code, X.AnyModifier, False, X.GrabModeAsync, X.GrabModeAsync)
        d.sync()

    @classmethod
    def connect(cls, keys, private=False):
        d = display.Display()
        root = d.screen().root
        if private:
            choices = []
            for w in root.query_tree().children:
                if w.get_attributes().map_state == X.IsViewable:
                    geom = w.get_geometry()
                    if geom.width >= 96 and geom.height >= 64:
                        choices.append((geom.width*geom.height, w))
            require(choices, 'Start a visible window in the game display first.')
            window = max(choices, key=lambda pair:pair[0])[1]
            window.set_input_focus(X.RevertToParent, X.CurrentTime)
            d.sync()
        else:
            window = d.get_input_focus().focus
            require(hasattr(window, 'id') and window.id != root.id, 'Focus a compatible game window.')
        return cls(d, window, keys)

    def check(self):
        require(getattr(self.d.get_input_focus().focus, 'id', None) == self.window.id, 'Target focus changed')
        require(self.window.get_attributes().map_state == X.IsViewable, 'Game hidden')
        while self.d.pending_events():
            e = self.d.next_event()
            if e.type == X.KeyPress and e.detail == self.stop_code:
                raise ValueError('F8 stop')
        down = self.d.query_keymap()
        def pressed(code):
            return bool(down[code//8] & (1 << (code%8)))
        require(not pressed(self.stop_code), 'F8 stop')
        return next((i+1 for i,code in enumerate(self.codes) if pressed(code)),0)

    def capture(self):
        self.check()
        g = self.window.get_geometry()
        require(g.depth == 24 and 96 <= g.width <= 4096 and 64 <= g.height <= 2304,
                'Use a visible 24-bit game window, up to 4096 × 2304.')
        buf = self.window.get_image(0,0,g.width,g.height,X.ZPixmap,0xffffffff)
        require(buf and len(buf.data) == g.width*g.height*4, 'Cannot read this game surface.')
        return Image.frombytes('RGB',(g.width,g.height),buf.data,'raw','BGRX')

    def send(self, kind, code, mask, x=1, y=1):
        event = kind(time=X.CurrentTime,root=self.root,window=self.window,child=X.NONE,
                     root_x=x,root_y=y,event_x=x,event_y=y,state=0,detail=code,same_screen=1)
        self.window.send_event(event,event_mask=mask)
        self.d.flush()

    def release(self):
        if self.held:
            self.send(event.KeyRelease,self.codes[self.held-1],X.KeyReleaseMask)
            self.held=0

    def act(self, action):
        self.check()
        if action==self.held:
            return
        self.release()
        if action:
            self.check()
            self.send(event.KeyPress,self.codes[action-1],X.KeyPressMask)
            self.held=action

    def restart(self, box):
        self.release()
        self.check()
        g=self.window.get_geometry()
        x=int((box['x']+box['w']/2)*g.width)
        y=int((box['y']+box['h']/2)*g.height)
        self.send(event.ButtonPress,1,X.ButtonPressMask,x,y)
        self.send(event.ButtonRelease,1,X.ButtonReleaseMask,x,y)

    def close(self):
        try:
            self.release()
            self.window.ungrab_key(self.stop_code,X.AnyModifier)
            self.d.sync()
        finally:
            self.d.close()
