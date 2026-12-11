import { useEffect, useRef, useState } from 'react';
import { Modal } from '../App';
import { installedImporters } from '../data/extensions';
import { errorMessage } from '../domain';

export default function ExtensionImport({ close, pick }: { close: () => void; pick: (id: string, file: File) => void }) {
  const [options, setOptions] = useState<Awaited<ReturnType<typeof installedImporters>>>();
  const [selected, setSelected] = useState('');
  const [error, setError] = useState('');
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    let active = true;
    void installedImporters().then(importers => {
      if (active) setOptions(importers);
    }).catch(cause => { if (active) setError(errorMessage(cause)); });
    return () => { active = false; };
  }, []);
  const importer = options?.find(item => item.id === selected) ?? options?.[0];
  return <Modal title="Import with an extension" close={close}>
    <div className="form-stack">
      {error ? <p role="alert">{error}</p> : !options ? <p role="status">Looking for installed importers…</p> : importer ? <>
        <label>Importer<select value={importer.id} onChange={event => setSelected(event.target.value)}>
          {options.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></label>
        <input type="file" hidden ref={input} accept={importer.extensions.join(',')} onChange={event => {
          const file = event.target.files?.[0];
          event.target.value = '';
          if (file) pick(importer.id, file);
        }} />
        <p className="muted">Choose a {importer.extensions.join(' or ')} file up to 1 MB.</p>
        <button className="button primary" onClick={() => input.current?.click()}>Choose input file</button>
      </> : <p>Install an importer from Forge extensions using the command palette.</p>}
    </div>
  </Modal>;
}
