import { session, type Settings, type Checkpoint } from './learn';
import type { Game } from './world';

type Order = { type: 'start'; game: Game; settings: Settings; prior?: Checkpoint } | { type: 'pause' | 'resume' };
let timer: ReturnType<typeof setTimeout> | undefined;
let advance: ReturnType<typeof session> | undefined;
let delay = 0;
function runBatch() {
  if (!advance) return;
  const progress = advance();
  self.postMessage(progress);
  if (progress.checkpoint) advance = undefined;
  else timer = setTimeout(runBatch, delay);
}
self.onmessage = ({ data }: MessageEvent<Order>) => {
  clearTimeout(timer);
  if (data.type === 'pause') return;
  if (data.type === 'start') {
    advance = session(data.game, data.settings, data.prior);
    delay = data.settings.lite ? 125 : 75;
  }
  runBatch();
};
