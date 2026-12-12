// Load analytics only for this page visit, after an adult explicitly opts in.
(() => {
  const site = '/gui-ai-trainer/';
  if (window !== window.top || location.protocol !== 'https:' || !location.hostname.endsWith('.github.io') ||
      ![site, site + 'index.html'].includes(location.pathname)) return;

  const host = document.createElement('div');
  const root = host.attachShadow({ mode: 'open' });
  root.innerHTML = `
    <style>
      :host { all: initial; position: fixed; bottom: max(6px, env(safe-area-inset-bottom));
        left: 6px; z-index: 2147483646; font: 14px/1.45 system-ui, sans-serif; color: #f8fafc }
      button, section { background: #172535; color: inherit; border: 1px solid #8795a5; border-radius: 9px }
      button { cursor: pointer; font: inherit; padding: 8px 11px }
      button:hover, button:focus-visible { background: #344d68; outline: 2px solid #6ee7dc }
      #toggle { font-size: 12px; padding: 4px 9px }
      section { position: absolute; bottom: 36px; left: 0; padding: 16px; overflow: auto;
        width: min(320px, 100vw - 50px); max-height: calc(100dvh - 90px); box-shadow: 0 5px 24px #0004 }
      p { margin: 9px 0 }
      a { color: #91e8e3 }
    </style>
    <button id="toggle" aria-expanded="false" aria-controls="choices">Analytics</button>
    <section id="choices" aria-label="Analytics preferences" hidden>
      <strong>Optional analytics for adults</strong>
      <p>Help improve this site by letting Google Analytics measure this visit.
      Google receives device information, your IP address and the site name. Analytics cookies and
      advertising features are disabled.</p>
      <p>If you’re under 18, keep analytics off. You can change your choice here at any time.
      Permission ends when this page reloads.</p>
      <p><a href="https://policies.google.com/technologies/partner-sites" target="_blank" rel="noreferrer">How Google uses data</a></p>
      <button id="off">Keep off</button>
      <button id="on">I’m 18+ and agree</button>
    </section>`;
  document.body.append(host);

  const toggle = root.getElementById('toggle');
  const choices = root.getElementById('choices');
  const off = root.getElementById('off');
  const on = root.getElementById('on');
  let frame;
  function show(open) {
    choices.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    if (open) off.focus();
    else toggle.focus();
  }
  toggle.onclick = () => show(choices.hidden);
  root.addEventListener('keydown', event => {
    if (event.key === 'Escape') show(false);
  });
  on.onclick = () => {
    if (frame) return;
    frame = document.createElement('iframe');
    frame.hidden = true;
    frame.referrerPolicy = 'no-referrer';
    frame.src = site + 'analytics.html';
    frame.onload = () => frame?.contentWindow.postMessage('allow-analytics', location.origin);
    root.append(frame);
    toggle.textContent = 'Analytics on';
    off.textContent = 'Turn off';
    on.hidden = true;
    show(false);
  };
  function stop() {
    if (!frame) return;
    frame.remove();
    frame = null;
    toggle.textContent = 'Analytics';
    off.textContent = 'Keep off';
    on.hidden = false;
  }
  off.onclick = () => {
    stop();
    show(false);
  };
  window.addEventListener('pagehide', stop);
})();
