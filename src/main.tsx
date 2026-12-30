import { createRoot } from 'react-dom/client';
import { App } from './App';
import './styles.css';

createRoot(document.getElementById('root')!).render(<App />);

if (import.meta.env.PROD && 'serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    const previous = navigator.serviceWorker.controller;
    if (previous) navigator.serviceWorker.addEventListener('controllerchange', () => {
      const notice = document.createElement('button');
      notice.className = 'button primary';
      notice.textContent = 'Forge updated · Save work, then reload';
      notice.style.cssText = 'position:fixed;bottom:16px;right:16px;max-width:90vw;z-index:100';
      notice.onclick = () => location.reload();
      document.body.append(notice);
    }, { once: true });
    void navigator.serviceWorker.register(new URL('./sw.js', document.baseURI), { updateViaCache: 'none' }).catch(error => {
      console.warn('Forge could not prepare offline access.', error);
    });
  }, { once: true });
}
