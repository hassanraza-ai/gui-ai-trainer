"""Optional CPU/CUDA learners. Import only when a neural method was selected."""
from collections import deque
from copy import deepcopy
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical, Normal


class Deep:
    def __init__(self, dim, n, method, cfg, capacity):
        torch.set_num_threads(1 if cfg['profile']=='lite' else 2)
        self.device = torch.device('cuda' if cfg['profile']!='lite' and cfg['gpu'] and torch.cuda.is_available() else 'cpu')
        self.method, self.n = method, n
        self.rng = random.Random(42)
        self.memory = deque(maxlen=capacity)
        self.roll = []
        width = {'lite': 32, 'balanced': 64, 'performance': 128}[cfg['profile']]
        self.models, self.opt = {}, {}
        self.updates = 0

        def net(name, inputs, outputs):
            m = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, outputs)).to(self.device)
            self.models[name] = m
            self.opt[name] = torch.optim.Adam(m.parameters(), lr=.001)
            return m

        self.actor = net('actor', dim, 2 if method=='sac' else n)
        if method == 'dqn':
            self.target = deepcopy(self.actor)
        if method == 'ppo':
            self.value = net('value', dim, 1)
        if method == 'sac':
            self.q1, self.q2 = net('q1', dim+1, 1), net('q2', dim+1, 1)
            self.t1, self.t2 = deepcopy(self.q1), deepcopy(self.q2)

    def t(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def fit(self, name, loss):
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        self.opt[name].zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.models[name].parameters(), 1.)
        self.opt[name].step()

    def gaussian(self, x):
        mu, logstd = self.actor(x).chunk(2, -1)
        d = Normal(mu, logstd.clamp(-4, 1).exp())
        z = d.rsample()
        a = z.tanh()
        return a, d.log_prob(z)-torch.log(1-a.square()+1e-6)

    @torch.no_grad()
    def act(self, x, train):
        v = self.t(x)
        logits = self.actor(v)
        if self.method == 'sac':
            command = float(self.gaussian(v)[0].item() if train else logits[0].tanh().item())
            return (0, 0.) if abs(command)<.08 else (1 if command<0 else 2, abs(command))
        if train and self.method == 'ppo':
            return int(Categorical(logits=logits).sample().item()), 1.
        if train and self.rng.random() < .05+.35/(1+self.updates/200):
            return self.rng.randrange(self.n), 1.
        return int(logits.argmax().item()), 1.

    def teach(self, x, action):
        out = self.actor(self.t(x))
        if self.method == 'sac':
            loss = (out[0].tanh() - [0., -1., 1.][action]).square()
        else:
            loss = -F.log_softmax(out, dim=0)[action]
        self.fit('actor', loss)

    def update(self, x, a, r, y, done, fraction):
        if self.method == 'ppo':
            self.roll.append((x, a, r))
            if len(self.roll)>=32 or done:
                self.ppo(y, done)
            return
        import numpy as np
        self.memory.append((x, a if self.method=='dqn' else [0., -fraction, fraction][a], r, y, done))
        if len(self.memory)<16:
            return
        self.updates += 1
        X, A, R, Y, D = [self.t(np.asarray(v)) for v in zip(*self.rng.sample(list(self.memory), 16))]
        if self.method == 'dqn':
            with torch.no_grad():
                target = R + .95*(1-D)*self.target(Y).max(1).values
            values = self.actor(X).gather(1, A.long()[:,None]).flatten()
            self.fit('actor', F.smooth_l1_loss(values, target))
            if self.updates%64==0:
                self.target.load_state_dict(self.actor.state_dict())
        else:
            with torch.no_grad():
                next_action, logp = self.gaussian(Y)
                joint = torch.cat([Y,next_action],1)
                target = R[:,None]+.95*(1-D[:,None])*(torch.minimum(self.t1(joint),self.t2(joint))-.15*logp)
            real = torch.cat([X,A[:,None]],1)
            self.fit('q1', F.mse_loss(self.q1(real), target))
            self.fit('q2', F.mse_loss(self.q2(real), target))
            action, logp = self.gaussian(X)
            joint = torch.cat([X,action],1)
            self.fit('actor', (.15*logp-torch.minimum(self.q1(joint),self.q2(joint))).mean())
            with torch.no_grad():
                for model, target_model in [(self.q1,self.t1),(self.q2,self.t2)]:
                    for p, t in zip(model.parameters(),target_model.parameters()):
                        t.lerp_(p,.02)

    def ppo(self, y, done):
        import numpy as np
        X,A,R=zip(*self.roll)
        x,a=self.t(np.stack(X)),self.t(A).long()
        self.roll.clear()
        self.updates += 1
        with torch.no_grad():
            old = Categorical(logits=self.actor(x)).log_prob(a)
            returns=[]
            g=0. if done else float(self.value(self.t(y)).item())
            for reward in reversed(R):
                g=reward+.95*g
                returns.append(g)
            ret=self.t(returns[::-1])
            adv=ret-self.value(x).flatten()
            if len(R)>1:
                adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        for _ in range(3):
            d=Categorical(logits=self.actor(x))
            ratio=(d.log_prob(a)-old).exp()
            clipped=ratio.clamp(.8,1.2)*adv
            self.fit('actor', -torch.minimum(ratio*adv,clipped).mean()-.01*d.entropy().mean())
            self.fit('value', F.smooth_l1_loss(self.value(x).flatten(),ret))

    def dump(self):
        return {name:{k:t.detach().cpu().tolist() for k,t in m.state_dict().items()} for name,m in self.models.items()}

    def restore(self, raw):
        from learner import array
        for name,m in self.models.items():
            m.load_state_dict({k:self.t(array(raw[name][k],tuple(v.shape))) for k,v in m.state_dict().items()})
        if self.method=='dqn':
            self.target.load_state_dict(self.actor.state_dict())
        if self.method=='sac':
            self.t1.load_state_dict(self.q1.state_dict())
            self.t2.load_state_dict(self.q2.state_dict())
