import { useEffect, useState } from 'react';
import { Modal } from '../App';
import { installExtension } from '../data/extensions';
import { errorMessage } from '../domain';

type Purchase = { sku: string; name: string; version: string };
type Listing = Purchase & { author: string; description: string; license: string; price: number };
const marketRoot = '/api/team/marketplace/';
const signIn = '/oauth2/start?rd=%2F%3Fmarketplace%3D1';
const price = new Intl.NumberFormat(undefined, { style: 'currency', currency: 'USD' });

async function market<T>(resource: string, sku?: string): Promise<T | null> {
  const response = await fetch(marketRoot + resource, {
    method: sku ? 'POST' : 'GET', cache: 'no-store', credentials: 'same-origin',
    headers: sku ? { 'Content-Type': 'application/json' } : {},
    body: sku ? JSON.stringify({ sku }) : undefined,
  });
  if (response.status === 401) return null;
  const data = await response.json().catch(() => undefined);
  if (!response.ok || data === undefined) throw new Error(data?.error ?? 'The marketplace is unavailable.');
  return data as T;
}

export default function Marketplace({ close }: { close: () => void }) {
  const [catalog, setCatalog] = useState<Listing[]>();
  const [library, setLibrary] = useState<Purchase[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError('');
    setStatus('');
    try { await action(); }
    catch (cause) { setError(errorMessage(cause)); }
    finally { setBusy(false); }
  }

  async function load() {
    const [list, purchases] = await Promise.all([market<Listing[]>('catalog'), market<Purchase[]>('library')]);
    setCatalog(list ?? []);
    setLibrary(purchases);
  }

  useEffect(() => { void run(load); }, []);

  function install(purchase: Purchase) {
    void run(async () => {
      const manifest = await market('manifest', purchase.sku);
      if (!manifest) { setLibrary(null); return; }
      await installExtension(new File([JSON.stringify(manifest)], purchase.sku + '.json', { type: 'application/json' }));
      setStatus(`${purchase.name} installed. Open Forge extensions to use its templates.`);
    });
  }

  function buy(listing: Listing) {
    void run(async () => {
      const result = await market<{ url?: string; owned?: boolean; processing?: boolean; retry?: boolean }>('checkout', listing.sku);
      if (!result) { setLibrary(null); return; }
      if (result.url && new URL(result.url).origin === 'https://checkout.stripe.com') {
        window.location.assign(result.url);
      } else if (result.owned) {
        await load();
      } else {
        setStatus(result.retry ? 'The previous checkout expired. Select the listing to start a new checkout.' : 'Payment confirmation is pending. Refresh purchases to check again.');
      }
    });
  }

  return <Modal title="Template marketplace" close={close}><div className="form-stack">
    <section aria-label="Marketplace catalog" className="form-stack">
      <h3>Templates</h3>
      {catalog?.map(item => <article key={item.sku} className="panel padding form-stack">
        <div><h4>{item.name}</h4><small>{item.author} · {item.version} · {item.license}</small></div>
        <p className="muted">{item.description}</p>
        {library?.some(purchase => purchase.sku === item.sku) ? <small>Purchased</small> :
          <button className="button" disabled={busy || !library} onClick={() => buy(item)}>Buy {item.name} · {price.format(item.price / 100)}</button>}
      </article>)}
      {catalog?.length === 0 && <p className="muted">The marketplace has no published templates.</p>}
    </section>
    <section aria-label="Marketplace purchases" className="form-stack">
      <div className="section-title"><h3>Purchases</h3><button className="button small" disabled={busy} onClick={() => { void run(load); }}>Refresh purchases</button></div>
      {library ? library.length ? <ul className="health-list">{library.map(item => <li key={item.sku}>
        <span>{item.name} · {item.version}</span><button className="button small" disabled={busy} onClick={() => install(item)}>Install {item.name}</button>
      </li>)}</ul> : <p className="muted">Your purchased templates appear here after payment is confirmed.</p> :
        <a className="button" href={signIn}>Sign in to buy templates</a>}
    </section>
    {busy && <p className="muted" role="status">Checking marketplace…</p>}
    {status && <p className="muted" role="status">{status}</p>}
    {error && <p className="negative" role="alert">{error}</p>}
  </div></Modal>;
}
