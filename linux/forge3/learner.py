"""Small CPU policies with optional deep backends. A checkpoint contains no game frames."""
import json
from pathlib import Path

import numpy as np
from vision import KEYS, Vision, data_file, require


def automatic(config):
    if config['method'] != 'auto':
        return config['method']
    return 'q' if config['profile'] == 'lite' or len(KEYS[config['layout']]) <= 2 else 'evolution'


def array(raw, shape):
    data = np.asarray(raw, dtype=np.float32)
    require(data.shape == shape and np.isfinite(data).all() and np.abs(data).max() <= 100000, 'Invalid weights')
    return data


class Brain:
    def __init__(self, cfg):
        self.cfg = cfg
        self.method = automatic(cfg)
        v = Vision(cfg)
        self.n = len(KEYS[cfg['layout']])+1
        self.dim = v.dims
        self.limit = v.capacity
        self.rng = np.random.default_rng(23)
        self.samples = self.rounds = 0
        self.table = {}
        self.teacher = np.zeros((self.n, self.dim+1), dtype=np.float32)
        self.demonstrations = 0
        self.elite = self.rng.normal(0, .04, (self.n, self.dim+1)).astype('float32')
        self.candidate = self.elite.copy()
        self.fitness = 0
        self.generation = []
        self.deep = None
        self.device = 'cpu'
        if self.method in ('dqn', 'ppo', 'sac'):
            try:
                from deep import Deep
            except ImportError as e:
                raise ValueError('Install optional PyTorch or choose Auto for CPU training.') from e
            self.deep = Deep(self.dim, self.n, self.method, cfg, self.limit)
            self.device = str(self.deep.device)

    def key(self, x):
        # Compress pooled brightness, motion and detected positions.
        half = (self.dim-6)//2
        cuts = [a.mean() for a in np.array_split(x[:half], 4)]
        return tuple(int(i) for i in np.clip(np.rint(np.array(cuts+[
            x[half:half*2].sum(), *x[-6:]]) * 5), -12, 12))

    def vector(self, x):
        v = np.append(x, 1.)
        return v / max(1., np.linalg.norm(v))

    def demonstrate(self, x, action):
        z = self.vector(x)
        scores = self.teacher @ z
        p = np.exp(scores-scores.max())
        p /= p.sum()
        p[action] -= 1
        self.teacher -= .35*np.outer(p, z)
        self.demonstrations += 1
        if self.method == 'evolution':
            self.elite -= .35*np.outer(p, z)
            self.candidate = self.elite.copy()
            self.generation.clear()
        if self.deep:
            self.deep.teach(x, action)
        if self.method == 'q':
            row = self.row(x)
            row[action] += .2*(1.-row[action])

    def row(self, x):
        key = self.key(x)
        if key not in self.table:
            if len(self.table) >= self.limit:
                del self.table[next(iter(self.table))]
            self.table[key] = np.zeros(self.n, dtype='float32')
        return self.table[key]

    def act(self, x, training):
        # Return the key index and fraction of one interval to hold it.
        if self.method == 'imitate' or (self.demonstrations and training and
                                        not self.deep and self.rng.random() < .3/(1+self.samples/500)):
            return int(np.argmax(self.teacher @ self.vector(x))), 1.
        if self.deep:
            return self.deep.act(x, training)
        if self.method == 'evolution':
            return int(np.argmax((self.candidate if training else self.elite) @ self.vector(x))), 1.
        if training and self.rng.random() < .05+.25/(1+self.samples/300):
            return int(self.rng.integers(self.n)), 1.
        row = self.table.get(self.key(x))
        if row is None and self.demonstrations:
            return int(np.argmax(self.teacher @ self.vector(x))), 1.
        return (0 if row is None else int(np.argmax(row))), 1.

    def update(self, x, a, r, y, terminal, fraction=1.):
        self.samples += 1
        self.rounds += int(terminal)
        if self.deep:
            self.deep.update(x, a, r, y, terminal, fraction)
        elif self.method == 'q':
            q = self.row(x)
            q[a] += .22*(r + (0 if terminal else .93*self.row(y).max())-q[a])
        elif self.method == 'evolution':
            self.fitness += r
            if terminal:
                self.generation.append((self.fitness, self.candidate.copy()))
                if len(self.generation) == 6:
                    self.generation.sort(key=lambda pair: pair[0], reverse=True)
                    self.elite = self.generation[0][1].copy()
                    self.candidate = self.elite.copy()
                    self.generation.clear()
                else:
                    self.candidate = self.elite+self.rng.normal(0, .09, self.elite.shape).astype('float32')
                self.fitness = 0

    def interrupt(self):
        self.fitness = 0
        if self.deep:
            self.deep.roll.clear()

    def save(self, path):
        data = dict(format='forge-linux-1', config=self.cfg, samples=self.samples, rounds=self.rounds,
                    teacher=self.teacher.tolist(), taught=self.demonstrations, elite=self.elite.tolist(),
                    table=[[k, v.tolist()] for k, v in self.table.items()],
                    deep=self.deep.dump() if self.deep else None)
        Path(path).write_text(json.dumps(data, allow_nan=False), encoding='utf-8')

    @classmethod
    def load(cls, cfg, path):
        data = data_file(path, 16*1024*1024)
        require(data['format'] == 'forge-linux-1' and data['config'] == cfg, 'Open the matching game setup first.')
        obj = cls(cfg)
        for k in ['samples', 'rounds', 'taught']:
            require(type(data[k]) is int and 0 <= data[k] <= 10**12)
        obj.samples, obj.rounds, obj.demonstrations = data['samples'], data['rounds'], data['taught']
        obj.teacher = array(data['teacher'], obj.teacher.shape)
        obj.elite = array(data['elite'], obj.elite.shape)
        obj.candidate = obj.elite.copy()
        require(len(data['table']) <= obj.limit)
        for key, row in data['table']:
            require(len(key) == 11 and all(type(i) is int and abs(i) <= 12 for i in key))
            obj.table[tuple(key)] = array(row, (obj.n,))
        if obj.deep:
            obj.deep.restore(data['deep'])
        return obj
