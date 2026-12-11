import { useState } from 'react';
import type { UpdateProject } from '../App';
import type { Project } from '../domain';
import { trialLoss } from '../ml/search';
import type { TrainingSession } from '../ml/session';
import { NumberField } from './ModelBuilder';

export function AutoML({ project, training, update, blocked }: { project: Project; training: TrainingSession; update: UpdateProject; blocked?: string }) {
  const [open, setOpen] = useState(false);
  const [trials, setTrials] = useState(8);
  const [minutes, setMinutes] = useState(5);
  const active = training.search?.projectId === project.id ? training.search : undefined;
  const id = active?.id ?? project.runs.find(run => run.trial)?.trial?.id;
  const results = id ? project.runs.filter(run => run.trial?.id === id).map(run => ({ run, loss: trialLoss(run) })) : [];
  const ranked = results.sort((a, b) => (a.loss ?? Infinity) - (b.loss ?? Infinity) || a.run.trial!.index - b.run.trial!.index);
  const best = ranked.find(result => result.loss !== null)?.run;
  const finished = results.filter(({ run }) => ['completed', 'stopped', 'failed'].includes(run.status)).length;
  const timeLeft = active && finished ? (Date.now() - active.started) / finished * (active.total - finished) / 1000 : undefined;
  const paused = training.context?.status === 'paused';
  const unavailable = Boolean(blocked || training.context || training.search);

  return <section className="panel padding form-stack" aria-label="AutoML">
    <div className="section-title"><div><h2>AutoML</h2><p>Search model settings and rank checkpoints by validation loss.</p></div>
      {!active && <button className="button small" aria-expanded={open} onClick={() => setOpen(value => !value)}>{open ? 'Hide search settings' : 'Configure search'}</button>}
    </div>
    {open && !active && <div className="form-stack">
      <div className="field-grid">
        <NumberField label="Trials" value={trials} min={8} max={20} update={setTrials} />
        <NumberField label="Budget in minutes" value={minutes} min={1} max={180} update={setMinutes} />
      </div>
      <small>Each trial uses the current epoch limit. The time budget includes pauses and stops after the current step.</small>
      {blocked && <p className="muted">{blocked}</p>}
      <div className="row-actions"><button className="button primary" disabled={unavailable} onClick={() => { void training.startSearch(project, trials, minutes); }}>Start search</button></div>
    </div>}
    {active && <div className="form-stack">
      <p role="status">{active.stopping ? 'Stopping the search…' : `${paused ? 'Paused · ' : ''}Trial ${active.current} of ${active.total}${timeLeft === undefined || paused ? '' : ` · about ${Math.max(1, Math.ceil(timeLeft / 60))} min for all trials`}`}</p>
      <progress max={active.total} value={Math.min(active.total, active.current - 1 + training.fraction)} aria-label="Search progress" />
      <div className="row-actions">
        <button className="button" disabled={Boolean(active.stopping) || !['running', 'paused'].includes(training.context?.status ?? '')} onClick={() => training.control(paused ? 'resume' : 'pause')}>{paused ? 'Resume search' : 'Pause search'}</button>
        <button className="button danger" disabled={Boolean(active.stopping)} onClick={() => training.stopSearch()}>Cancel search</button>
      </div>
    </div>}
    {ranked.length > 0 && <>
      <div className="table-wrap"><table aria-label="Search results"><thead><tr>{['Trial', 'Validation loss', 'Learning rate', 'Width', 'Dropout', 'Augmentation', 'Status'].map(name => <th scope="col" key={name}>{name}</th>)}</tr></thead>
        <tbody>{ranked.map(({ run, loss }) => <tr key={run.id}>
          <th scope="row">{run.trial!.index}{run.id === best?.id && ' · Best'}</th><td>{loss?.toFixed(4) ?? '—'}</td><td>{run.config.learningRate.toPrecision(3)}</td>
          <td>{run.trial!.width}×</td><td>{run.trial!.dropout ?? 'Current'}</td><td>{run.trial!.augmentation === null ? 'Current' : `${run.trial!.augmentation}×`}</td><td>{run.status === 'running' && !active ? 'interrupted' : run.status}</td>
        </tr>)}</tbody></table></div>
      {best && <div className="row-actions"><button className="button" disabled={Boolean(training.search || training.context)} onClick={() => update(value => ({
        ...value, model: best.model, augment: best.augment, config: { ...value.config, learningRate: best.config.learningRate },
      }))}>Apply best settings</button></div>}
    </>}
  </section>;
}
