(() => {
  const site = '/gui-ai-trainer/';
  if (window !== window.top || location.protocol !== 'https:' || !location.hostname.endsWith('.github.io') ||
      ![site, site + 'index.html'].includes(location.pathname)) return;

  const host = document.createElement('div');
  const root = host.attachShadow({ mode: 'open' });
  host.style.display = 'contents';
  root.innerHTML = `
    <style>
      dialog { box-sizing: border-box; width: min(24rem, 92vw); max-height: 88dvh; overflow: auto;
        padding: 20px; background: #172535; color: #f8fafc; border: 1px solid #8795a5;
        border-radius: 12px; font: 14px/1.5 system-ui, sans-serif; box-shadow: 0 5px 24px #0004 }
      dialog::backdrop { background: #06132180 }
      header { display: flex; align-items: center; justify-content: space-between; gap: 10px }
      strong { font-size: 17px }
      button { cursor: pointer; background: transparent; color: inherit; border: 1px solid #8795a5;
        border-radius: 8px; font: inherit; padding: 8px 11px; margin-block: 3px }
      button:hover, button:focus-visible { background: #344d68; outline: 2px solid #6ee7dc }
      #close { font-size: 22px; line-height: 1; border: none }
      p { margin: 10px 0 }
      a { color: #91e8e3 }
    </style>
    <dialog aria-labelledby="heading">
      <header><strong id="heading">Privacy &amp; analytics</strong>
        <button type="button" id="close" aria-label="Close privacy settings">×</button>
      </header>
      <b id="state" role="status"></b>
      <p>Google Analytics counts visits and uses analytics cookies where enabled.
      Google receives the page path, device information and IP address. Advertising is off.</p>
      <p>Microsoft Clarity records masked interactions, including clicks and scrolling,
      to produce heatmaps and session replays.</p>
      <p id="status">Turning analytics off stops future measurement and clears analytics cookies
      across these GitHub Pages sites in this browser.</p>
      <p><a id="privacy" target="_blank" rel="noreferrer">Google privacy</a> · <a id="microsoft" target="_blank" rel="noreferrer">Microsoft privacy</a></p>
      <button id="action" autofocus>Turn off</button>
      <button id="cookies" hidden>Allow analytics cookies</button>
    </dialog>`;
  root.getElementById('privacy').href = 'https://policies.google.com/technologies/partner-sites';
  root.getElementById('microsoft').href = 'https://privacy.microsoft.com/privacystatement';
  document.body.append(host);

  const key = 'pages.analytics.disabled';
  const state = root.getElementById('state');
  const choices = root.querySelector('dialog');
  const action = root.getElementById('action');
  const cookies = root.getElementById('cookies');
  const status = root.getElementById('status');
  const privateMode = navigator.globalPrivacyControl === true || navigator.doNotTrack === '1';
  let frame;

  // The trigger follows the app's own menus and survives component re-renders.
  customElements.define('privacy-settings', class extends HTMLElement {
    constructor() {
      super();
      const control = this.attachShadow({ mode: 'open' });
      control.innerHTML = `
        <style>
          :host { display: inline-block; vertical-align: middle }
          button { font: inherit; font-size: 0.825rem; line-height: 1.5; font-weight: 500;
            cursor: pointer; color: inherit; background: transparent; border: 0; padding: 5px 0;
            text-decoration: underline; text-underline-offset: 3px }
          button:hover { text-decoration-thickness: 2px }
          button:focus-visible { outline: 2px solid currentColor; outline-offset: 2px }
        </style>
        <button type="button" aria-haspopup="dialog">Privacy &amp; analytics</button>`;
      control.querySelector('button').onclick = () => {
        cookies.hidden = !frame || document.cookie.split('; ').some(item => item.startsWith('_ga_SHWY9FXZK6='));
        choices.showModal();
      };
    }
  });
  root.getElementById('close').onclick = () => choices.close();
  choices.addEventListener('keydown', event => event.stopPropagation());

  // Avoid recording imported links, query parameters or private sharing fragments.
  function safeForReplay() {
    return !location.search && !/[=?&]/.test(location.hash);
  }

  // Load Microsoft's versioned runtime with CORS for cross-origin isolated pages.
  // Set strict masking and disable cookie storage before the first snapshot.
  let clarityScript;
  let replayActive = false;

  function startClarity() {
    if (!frame || !safeForReplay() || replayActive) return;
    if (typeof window.clarity === 'function') {
      document.body.setAttribute('data-clarity-mask', 'true');
      window.clarity('start', {
        projectId: 'zrx0ml1gmb', upload: 'https://s.clarity.ms/collect',
        track: false, content: false, cookies: []
      });
      window.clarity('consentv2', { ad_Storage: 'denied', analytics_Storage: 'denied' });
      replayActive = true;
      return;
    }
    if (clarityScript) return;
    clarityScript = document.createElement('script');
    clarityScript.async = true;
    clarityScript.crossOrigin = 'anonymous';
    clarityScript.referrerPolicy = 'no-referrer';
    clarityScript.integrity = 'sha384-EulskTG3VlE3QzDhQL3lKPrNbRmMMysRAVap3AGoXRZ+qHqYnkrYPzoTiIB0VKOi';
    clarityScript.src = 'https://scripts.clarity.ms/0.8.82-beta/clarity.js';
    clarityScript.onload = startClarity;
    document.head.append(clarityScript);
  }

  function stopClarity() {
    if (replayActive) window.clarity('stop');
    replayActive = false;
  }

  window.addEventListener('hashchange', () => {
    if (!safeForReplay()) stopClarity();
  });

  function clearAnalyticsCookies() {
    if (!navigator.cookieEnabled) return;
    for (const name of ['_ga', '_ga_SHWY9FXZK6', '_clck', '_clsk']) {
      document.cookie = name + '=; Max-Age=0; Path=/; Secure; Domain=' + location.hostname;
    }
  }

  function update(enabled, accepted) {
    if (enabled && !frame) {
      const visit = document.createElement('iframe');
      visit.hidden = true;
      visit.referrerPolicy = 'no-referrer';
      visit.src = site + 'analytics.html';
      visit.onload = () => {
        if (visit !== frame) return;
        visit.contentWindow.postMessage(accepted ? 'analytics-accepted' : 'analytics-default', location.origin);
      };
      frame = visit;
      root.append(visit);
      startClarity();
    } else if (!enabled) {
      stopClarity();
      frame?.remove();
      frame = null;
      cookies.hidden = true;
      clearAnalyticsCookies();
    } else if (accepted) {
      frame.contentWindow.postMessage('analytics-accepted', location.origin);
    }
    state.textContent = enabled ? 'Analytics on' : 'Analytics off';
    action.textContent = enabled ? 'Turn off' : 'Turn on with analytics cookies';
  }

  function sync() {
    let preference = '1';
    try {
      preference = localStorage.getItem(key);
    } catch {
      status.textContent = 'Storage is unavailable. Analytics stays off.';
      action.hidden = true;
    }
    if (privateMode) {
      status.textContent = 'Your browser privacy settings keep analytics off.';
      action.hidden = true;
    }
    update(preference !== '1' && !privateMode, preference === '0');
  }
  function choose(enabled) {
    try {
      localStorage.setItem(key, enabled ? '0' : '1');
    } catch {
      update(false);
      status.textContent = 'Analytics is off for this page. Your browser could not save the choice.';
      action.hidden = true;
      return;
    }
    sync();
    choices.close();
  }
  action.onclick = () => choose(!frame);
  cookies.onclick = () => choose(true);
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) sync();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) sync();
  });
  sync();
})();
