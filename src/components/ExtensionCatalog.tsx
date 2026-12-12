import { hasExecutableCapability } from '../data/extension-manifest';
import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import { Download, FileUp, Plus, Trash2 } from 'lucide-react';
import { Modal } from '../App';
import { curatedExtensions, installExtension, previewExtension, registry, uninstallExtension, projectFromInstalledExtension, type Extension } from '../data/extensions';
import { errorMessage, type Project } from '../domain';

export function ExtensionCatalog({ close, create }: { close: () => void; create: (project: Project) => Promise<void> }) {
  const [entries, setEntries] = useState<Extension[]>();
  const [working, setWorking] = useState(false);
  const [failure, setFailure] = useState('');
  const [review, setReview] = useState<{ source: File | string; manifest: Extension }>();
  const file = useRef<HTMLInputElement>(null);
  const lock = useRef(false);
  useEffect(() => {
    let active = true;
    void registry().then(value => { if (active) setEntries(value); }).catch(error => { if (active) setFailure(errorMessage(error)); });
    return () => { active = false; };
  }, []);

  async function change(action: () => Promise<unknown>) {
    if (lock.current) return;
    lock.current = true;
    setWorking(true);
    setFailure('');
    try { await action(); setEntries(await registry()); }
    catch (error) { setFailure(errorMessage(error)); }
    finally { lock.current = false; setWorking(false); }
  }

  function prepare(source: File | string) {
    void change(async () => {
      const manifest = await previewExtension(source);
      if (hasExecutableCapability(manifest)) setReview({ source, manifest });
      else await installExtension(source);
    });
  }

  function importFile(event: ChangeEvent<HTMLInputElement>) {
    const chosen = event.target.files?.[0];
    event.target.value = '';
    if (chosen) prepare(chosen);
  }

  return <Modal title="Forge extensions" close={close}>
    <div className="form-stack">
      <div className="row-actions">
        <input ref={file} hidden type="file" accept=".json,application/json" onChange={importFile} />
        <button className="button" disabled={working} onClick={() => file.current?.click()}><FileUp size={15} /> Import extension manifest</button>
      </div>
      <section aria-label="Curated catalog" className="form-stack"><h3>Curated catalog</h3>
        {curatedExtensions.map(item => <div className="panel padding form-stack" key={item.id}>
          <strong>{item.name}</strong><p className="muted">{item.description}</p>
          <button className="button small" disabled={working || entries?.some(entry => entry.id === item.id)} onClick={() => prepare(item.id)}>
            <Download size={14} /> {entries?.some(entry => entry.id === item.id) ? 'Installed' : 'Install'} {item.name}
          </button>
        </div>)}
      </section>
      <section aria-label="Installed extensions" className="form-stack"><h3>Installed extensions</h3>
        {!entries ? <p role="status">Loading installed extensions…</p> : !entries.length ? <p className="muted">Install an extension to use its templates.</p> : entries.map(item => <div className="panel padding form-stack" key={item.id}>
          <strong>{item.name}</strong><small>{item.author} · {item.version}</small>
          <div className="row-actions">{item.templates.map(template => <button className="button small" key={template.name} disabled={working} onClick={() => {
            void change(async () => create(await projectFromInstalledExtension(item.id, template.name)));
          }}><Plus size={14} /> {template.name}</button>)}</div>
          {item.node && <p className="muted">{item.node.name} is available under Tabular preprocessing in Data.</p>}
          {item.exporter && <p className="muted">{item.exporter.name} is available under Export with an extension in Ship.</p>}
          {item.importer && <p className="muted">{item.importer.name} is available under Import with an extension in tabular projects.</p>}
          <button className="button small" disabled={working} onClick={() => { void change(() => uninstallExtension(item.id)); }}><Trash2 size={14} /> Uninstall {item.name}</button>
        </div>)}
      </section>
      {review && <section className="panel padding form-stack" aria-label="Confirm extension permissions">
        <h3>Install {review.manifest.name}</h3>
        <p>{review.manifest.author} · {review.manifest.version}</p>
        {review.manifest.importer && <p>The importer can read the file you choose and return rows for review.</p>}
        {review.manifest.node && <p>The node can transform the encoded feature vectors of projects where you select it.</p>}
        {review.manifest.exporter && <p>The exporter can read the selected run’s settings and metrics and produce a downloadable report.</p>}
        <p>Extensions run without network or direct workspace access.</p>
        <div className="row-actions">
          <button className="button primary" disabled={working} onClick={() => {
            void change(async () => { await installExtension(review.source); setReview(undefined); });
          }}>Allow and install</button>
          <button className="button" disabled={working} onClick={() => setReview(undefined)}>Cancel install</button>
        </div>
      </section>}
      {failure && <p className="negative" role="alert">{failure}</p>}
    </div>
  </Modal>;
}
