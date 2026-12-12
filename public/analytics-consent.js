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
      <strong>Cookieless page measurement</strong>
      <p>When on, Google Analytics automatically counts page visits. Google receives
      the page path, device information and your IP address. Analytics cookies and
      advertising features are disabled.</p>
      <p id="status">Turning this off stops future measurement across these GitHub Pages
      sites in this browser. Your choice is saved locally.</p>
      <p><a href="https://policies.google.com/technologies/partner-sites" target="_blank" rel="noreferrer">How Google uses data</a></p>
      <button id="action">Turn off</button>
    </section>`;
  document.body.append(host);

  const key = 'pages.analytics.disabled';
  const toggle = root.getElementById('toggle');
  const choices = root.getElementById('choices');
  const action = root.getElementById('action');
  const status = root.getElementById('status');
  const privateMode = navigator.globalPrivacyControl === true || navigator.doNotTrack === '1';
  let frame;

  function show(open) {
    choices.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    if (!open) toggle.focus();
    else if (!action.hidden) action.focus();
  }
  toggle.onclick = () => show(choices.hidden);
  root.addEventListener('keydown', event => {
    if (event.key === 'Escape') show(false);
  });

  function update(enabled) {
    if (enabled && !frame) {
      const visit = document.createElement('iframe');
      visit.hidden = true;
      visit.referrerPolicy = 'no-referrer';
      visit.src = site + 'analytics.html';
      visit.onload = () => {
        if (visit === frame) visit.contentWindow.postMessage('allow-analytics', location.origin);
      };
      frame = visit;
      root.append(visit);
    } else if (!enabled && frame) {
      frame.remove();
      frame = null;
    }
    toggle.textContent = enabled ? 'Analytics on' : 'Analytics off';
    action.textContent = enabled ? 'Turn off' : 'Turn on';
  }

  function sync() {
    let enabled = false;
    try {
      enabled = localStorage.getItem(key) !== '1';
    } catch {
      status.textContent = 'Storage is unavailable. Analytics stays off.';
      action.hidden = true;
    }
    if (privateMode) {
      status.textContent = 'Your browser privacy settings keep analytics off.';
      action.hidden = true;
    }
    update(enabled && !privateMode);
  }
  action.onclick = () => {
    const enabled = !frame;
    try {
      if (enabled) localStorage.removeItem(key);
      else localStorage.setItem(key, '1');
    } catch {
      update(false);
      status.textContent = 'Analytics is off for this page. Your browser could not save the choice.';
      action.hidden = true;
      return;
    }
    update(enabled);
    show(false);
  };
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) sync();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) sync();
  });
  sync();
})();
