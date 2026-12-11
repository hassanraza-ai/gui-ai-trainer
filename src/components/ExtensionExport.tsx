import { useEffect, useState } from 'react';
import { Modal } from '../App';
import { installedExporters } from '../data/extensions';
import { errorMessage } from '../domain';

export default function ExtensionExport({ close, confirm }: { close: () => void; confirm: (id: string) => void }) {
  const [options, setOptions] = useState<Awaited<ReturnType<typeof installedExporters>>>();
  const [selected, setSelected] = useState('');
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    void installedExporters().then(exporters => {
      if (active) setOptions(exporters);
    }).catch(cause => { if (active) setError(errorMessage(cause)); });
    return () => { active = false; };
  }, []);
  const exporter = options?.find(item => item.id === selected) ?? options?.[0];
  return <Modal title="Export with an extension" close={close}>
    <div className="form-stack">
      {error ? <p role="alert">{error}</p> : !options ? <p role="status">Looking for installed exporters…</p> : exporter ? <>
        <label>Exporter<select value={exporter.id} onChange={event => setSelected(event.target.value)}>
          {options.map(item => <option value={item.id} key={item.id}>{item.name}</option>)}
        </select></label>
        <p className="muted">Use the selected run’s settings and metrics to create a report.</p>
        <button className="button primary" onClick={() => confirm(exporter.id)}>Download extension report</button>
      </> : <p>Install an exporter from Forge extensions using the command palette.</p>}
    </div>
  </Modal>;
}
