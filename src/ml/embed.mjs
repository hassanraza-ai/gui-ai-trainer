class ForgePlayground extends HTMLElement {
  static observedAttributes = ['src', 'theme', 'input', 'title'];

  connectedCallback() {
    if (!this.shadowRoot) this.attachShadow({ mode: 'open' });
    this.showDemo();
  }

  attributeChangedCallback() {
    if (this.isConnected) this.showDemo();
  }

  showDemo() {
    const source = this.getAttribute('src');
    const shadow = this.shadowRoot;
    if (!source || !shadow) return;
    let address;
    try {
      address = new URL(source, document.baseURI);
      if (!['https:', 'http:'].includes(address.protocol) || address.username || address.password) throw new Error();
      if (address.pathname.endsWith('/model.json')) address = new URL('index.html', address);
    } catch {
      shadow.textContent = 'Choose an HTTP or HTTPS URL for the Forge playground.';
      return;
    }
    const theme = this.getAttribute('theme');
    const input = this.getAttribute('input');
    if (['light', 'dark', 'auto'].includes(theme)) address.searchParams.set('theme', theme);
    if (input === 'webcam') address.searchParams.set('input', 'webcam');
    const frame = document.createElement('iframe');
    frame.src = address.href;
    frame.title = this.getAttribute('title') || 'Forge model playground';
    frame.width = '100%';
    frame.height = '580';
    frame.loading = 'lazy';
    frame.referrerPolicy = 'no-referrer';
    if (input === 'webcam') frame.allow = 'camera';
    shadow.replaceChildren(frame);
  }
}

if (!customElements.get('forja-playground')) customElements.define('forja-playground', ForgePlayground);
