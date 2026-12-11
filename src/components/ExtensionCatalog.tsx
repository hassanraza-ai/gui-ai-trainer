import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import { Download, FileUp, Plus, Trash2 } from 'lucide-react';
import { Modal } from '../App';
import { curatedExtensions, installExtension, registry, uninstallExtension, projectFromInstalledExtension, type Extension } from '../data/extensions';
import { errorMessage, type Project } from '../domain';

export function ExtensionCatalog({ close, create }: { close: () => void; create: (project: Project) => Promise<void> }) {
  const [entries, setEntries] = useState<Extension[]>();
  const [working, setWorking] = useState(false);
  const [failure, setFailure] = useState('');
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

  function importFile(event: ChangeEvent<HTMLInputElement>) {
    const chosen = event.target.files?.[0];
    event.target.value = '';
    if (chosen) void change(() => installExtension(chosen));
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
          <button className="button small" disabled={working || entries?.some(entry => entry.id === item.id)} onClick={() => { void change(() => installExtension(item.id)); }}>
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
          <button className="button small" disabled={working} onClick={() => { void change(() => uninstallExtension(item.id)); }}><Trash2 size={14} /> Uninstall {item.name}</button>
        </div>)}
      </section>
      {failure && <p className="negative" role="alert">{failure}</p>}
    </div>
  </Modal>;
}
