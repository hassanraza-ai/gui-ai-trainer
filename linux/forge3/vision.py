"""Observation and reward signals for the local Linux trainer."""
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

KEYS = {'steer': ['Left', 'Right'], 'arrows': ['Left', 'Right', 'Up', 'Down'],
        'wasd': ['a', 'd', 'w', 's'], 'jump': ['space'], 'drive': ['Left', 'Right', 'space']}
# grayscale resolution, pooled side, target samples per second, replay limit
TIERS = {'lite': (84, 7, 8, 512), 'balanced': (128, 10, 12, 1600), 'performance': (192, 14, 18, 4096)}
ROLES = ('field', 'bar', 'score', 'player', 'goal', 'end', 'restart')
METHODS = ('auto', 'q', 'imitate', 'evolution', 'dqn', 'ppo', 'sac')


def require(condition, message='Invalid vision setup'):
    if not condition:
        raise ValueError(message)


def data_file(path, limit=16384):
    with Path(path).open('rb') as f:
        raw = f.read(limit + 1)
    require(len(raw) <= limit, 'File is too large')
    return json.loads(raw)


def validate(s):
    require(set(s) == {'format', 'profile', 'layout', 'method', 'restart', 'gpu', 'regions'})
    require(s['format'] == 'forge-vision-1' and s['profile'] in TIERS and s['layout'] in KEYS)
    require(s['method'] in METHODS and (s['method'] != 'sac' or s['layout'] == 'steer'))
    require(type(s['restart']) is bool and type(s['gpu']) is bool)
    require(isinstance(s['regions'], list) and len(s['regions']) <= len(ROLES))
    seen = set()
    for r in s['regions']:
        require(set(r) == {'role', 'x', 'y', 'w', 'h', 'weight', 'color', 'threshold'})
        require(r['role'] in ROLES and r['role'] not in seen)
        seen.add(r['role'])
        for key in ('x', 'y', 'w', 'h', 'weight', 'threshold'):
            require(type(r[key]) in (float, int) and math.isfinite(r[key]))
        for pos, size in [('x', 'w'), ('y', 'h')]:
            require(r[pos] >= 0 and r[size] >= .01 and r[pos] + r[size] <= 1.00001)
        require(-10 <= r['weight'] <= 10 and 0 <= r['threshold'] <= 1)
        require(isinstance(r['color'], list) and len(r['color']) == 3 and
                all(type(v) is int and 0 <= v <= 255 for v in r['color']))
    require(not s['restart'] or {'end', 'restart'} <= seen)
    return s


def crop(frame, r):
    w, h = frame.size
    x, y = int(r['x'] * w), int(r['y'] * h)
    return frame.crop((x, y, x + max(1, round(r['w']*w)), y + max(1, round(r['h']*h))))


def digits(part):
    """Read only numeric pixels. No temporary image files or network."""
    import io
    buf = io.BytesIO()
    part.convert('L').resize((240, 72)).save(buf, format='PNG')
    try:
        result = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '7',
                                 '-c', 'tessedit_char_whitelist=0123456789'],
                                input=buf.getvalue(), capture_output=True, timeout=.6)
        number = result.stdout.strip()
        if number.isdigit() and len(number) <= 10:
            return int(number)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


class Vision:
    def __init__(self, config):
        self.side, self.grid, self.rate, self.capacity = TIERS[config['profile']]
        self.regions = {r['role']: r for r in config['regions']}
        self.dims = self.grid**2 * 2 + 6
        self.has_ocr = bool(shutil.which('tesseract'))
        self.reset()

    def reset(self):
        self.previous = None
        self.stats = {}
        self.matches = 0
        self.last_ocr = -10

    def inspect(self, image):
        frame = image.convert('RGB')
        play = crop(frame, self.regions['field']) if 'field' in self.regions else frame
        gray = play.convert('L').resize((self.side, self.side), Image.Resampling.BILINEAR)
        pixels = np.asarray(gray.resize((self.grid, self.grid), Image.Resampling.BOX), dtype=np.float32).flatten()/255
        change = pixels-self.previous if self.previous is not None else pixels*0
        self.previous = pixels
        readings = self.stats.copy()
        reward = 0.
        coords = {}
        for label, r in self.regions.items():
            if label in ('field', 'restart'):
                continue
            part = crop(frame, r)
            if label == 'score':
                if self.has_ocr and time.monotonic()-self.last_ocr >= 1:
                    self.last_ocr = time.monotonic()
                    n = digits(part)
                    if n is not None:
                        reward += np.clip(n-self.stats.get(label, n), -1, 1)*r['weight']
                        readings[label] = n
                continue
            arr = np.asarray(part.resize((48, 32)), dtype=np.int16)
            mask = np.max(np.abs(arr-r['color']), axis=2) <= 42
            fill = float(mask.mean())
            readings[label] = fill
            if label == 'bar':
                reward += (fill-self.stats.get(label, fill))*r['weight']
            if label in ('player', 'goal') and mask.any():
                y, x = np.nonzero(mask)
                coords[label] = (r['x']+r['w']*float(x.mean()+.5)/48, r['y']+r['h']*float(y.mean()+.5)/32)
            if label == 'goal' and self.stats.get(label, fill) < r['threshold'] <= fill:
                reward += r['weight']
            if label == 'end':
                self.matches = self.matches+1 if fill >= max(.01, r['threshold']) else 0
                if self.matches == 2:
                    reward += r['weight']
        if len(coords) == 2:
            gap = math.dist(coords['player'], coords['goal'])
            reward += (self.stats.get('gap', gap)-gap)*self.regions['player']['weight']
            readings['gap'] = gap
        else:
            readings.pop('gap', None)
        self.stats = readings
        extra = [*coords.get('player', (0, 0)), *coords.get('goal', (0, 0)),
                 readings.get('bar', 0), readings.get('end', 0)]
        return np.concatenate([pixels, change, extra]).astype('float32'), float(np.clip(reward, -10, 10)), self.matches >= 2
