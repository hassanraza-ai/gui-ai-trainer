import { probe } from './device';

self.addEventListener('message', () => {
  self.postMessage(probe());
});
