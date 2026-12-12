import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { annotationKind, applyReview, publishReview, reviewLimit, type ReviewPatch, type ReviewRecipe, type ReviewSample } from '../data/dataset-review';
import { errorMessage, isRegression, splitNames, type Project } from '../domain';
import type { UpdateProject } from '../App';

type RequestTeam = <T>(path: string, method?: string, value?: unknown) => Promise<T>;
const pageSize = 15;
const SpatialReview = lazy(() => import('./SharedSpatialReview'));
const itemNames = { boxes: 'box', regions: 'region', keypoints: 'landmark' };
function annotationCount(annotation: ReviewSample['annotation'], kind: keyof typeof itemNames) {
  if (!annotation) return 'Unreviewed';
  const count = annotation.items.length;
  const plural = count === 1 ? '' : kind === 'boxes' ? 'es' : 's';
  return `${count} ${itemNames[kind]}${plural}`;
}

export default function SharedDatasetReview({ path, recipe, project, update, readOnly, request }: {
  path: string; recipe: ReviewRecipe; project?: Project; update: UpdateProject; readOnly: boolean; request: RequestTeam;
}) {
  const [open, setOpen] = useState(false);
  const [samples, setSamples] = useState<ReviewSample[]>([]);
  const [filter, setFilter] = useState('');
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [status, setStatus] = useState('');
  const [selected, setSelected] = useState<ReviewSample>();
  const [spatialProblem, setSpatialProblem] = useState('');
  const savedRevision = useRef<number>(undefined);
  const changing = useRef(false);
  const revision = useRef(0);
  const local = project?.task === recipe.task ? project : undefined;
  const localAssets = useMemo(() => new Map(local?.samples.filter(sample => !sample.excluded).map(sample => [sample.hash, sample])), [local?.samples]);
  const kind = annotationKind(recipe.task);
  const localImage = selected && localAssets.get(selected.hash);

  useEffect(() => {
    if (!open) return;
    let active = true;
    let fetching = false;
    async function refresh() {
      if (fetching || changing.current) return;
      fetching = true;
      const start = revision.current;
      try {
        const result = await request<{ samples?: ReviewSample[]; revision: number }>(`${path}?since=${savedRevision.current ?? ''}`);
        if (active && start === revision.current) {
          if (result.samples) setSamples(result.samples);
          savedRevision.current = result.revision;
        }
      } catch (error) {
        if (active && start === revision.current) setProblem(errorMessage(error));
      } finally {
        fetching = false;
        if (active) setLoading(false);
      }
    }
    setLoading(true);
    void refresh();
    const interval = window.setInterval(() => { void refresh(); }, 3000);
    return () => { active = false; window.clearInterval(interval); };
  }, [open, path, request]);

  async function change(operation: () => Promise<void>, onError = setProblem) {
    if (changing.current) return;
    changing.current = true;
    revision.current++;
    setBusy(true);
    setProblem('');
    setStatus('');
    try { await operation(); }
    catch (error) { onError(errorMessage(error)); }
    finally { changing.current = false; setBusy(false); }
  }

  async function patchSample(patch: ReviewPatch) {
    const { sample } = await request<{ sample: ReviewSample }>(path, 'PATCH', patch);
    setSamples(items => items.map(item => item.hash === sample.hash ? sample : item));
  }

  function edit(patch: ReviewPatch) {
    void change(() => patchSample(patch));
  }

  const visible = samples.filter(sample => sample.name.toLowerCase().includes(filter.trim().toLowerCase()));
  const pages = Math.max(1, Math.ceil(visible.length / pageSize));
  const current = Math.min(page, pages);
  const matches = samples.some(sample => localAssets.has(sample.hash));

  return <details onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Shared dataset review</summary>
    {open && <section className="form-stack top-gap" aria-label="Shared dataset review">
      <p className="muted">Review filenames, labels, annotations and splits. Example files and checkpoints remain on each member’s device.</p>
      <div className="row-actions">
        {!readOnly && local && localAssets.size > 0 && <button className="button small" disabled={busy} onClick={() => {
          void change(async () => {
            const published = publishReview(local, recipe);
            if (published.length > reviewLimit) throw new Error(`Select a project with at most ${reviewLimit} examples for shared review.`);
            const { added } = await request<{ added: number }>(path, 'POST', { samples: published });
            setSamples((await request<{ samples: ReviewSample[] }>(path)).samples);
            setStatus(`${added} ${added === 1 ? 'example' : 'examples'} added to review.`);
          });
        }}>{kind ? 'Publish annotations and splits' : 'Publish labels and splits'}</button>}
        {matches && <button className="button small" disabled={busy} onClick={() => {
          update(value => applyReview(value, recipe, samples));
          setStatus('Applied the review to matching local examples.');
        }}>Apply to local project</button>}
      </div>
      {loading ? <small role="status">Opening dataset review…</small> : !samples.length ? <small className="muted">This review is empty.</small> : <>
        <label>Search review<input type="search" value={filter} onChange={event => { setFilter(event.target.value); setPage(1); }} /></label>
        <div className="table-wrap"><table aria-label="Review examples">
          <thead><tr><th scope="col">Example</th>{!isRegression(recipe.task) && <th scope="col">{kind ? 'Annotations' : 'Labels'}</th>}<th scope="col">Split</th></tr></thead>
          <tbody>{visible.slice((current - 1) * pageSize, current * pageSize).map(sample => <tr key={sample.hash}>
            <th scope="row">{sample.name}</th>
            {!isRegression(recipe.task) && <td>
              {kind ? <div className="row-actions">
                <span>{annotationCount(sample.annotation, kind)}</span>
                {localAssets.has(sample.hash) && <button className="button small" disabled={busy}
                  aria-label={`${readOnly ? 'View' : 'Edit'} annotations for ${sample.name}`} onClick={() => {
                    setSelected(sample); setSpatialProblem('');
                  }}>{readOnly ? 'View' : 'Edit'}</button>}
              </div> : readOnly ? recipe.labels.filter(label => sample.labels.includes(label.id)).map(label => label.name).join(', ') || 'Unlabeled'
                : recipe.task === 'image-multilabel' ? <details><summary>{sample.labels.length} labels</summary>
                  {recipe.labels.map(label => <label className="checkline" key={label.id}>
                    <input type="checkbox" checked={sample.labels.includes(label.id)} disabled={busy} onChange={event => edit({
                      hash: sample.hash, key: 'labels', before: sample.labels,
                      value: event.target.checked ? [...sample.labels, label.id] : sample.labels.filter(id => id !== label.id),
                    })} />{label.name}
                  </label>)}
                </details> : <select aria-label={`Label for ${sample.name}`} disabled={busy} value={sample.labels[0] ?? ''} onChange={event => edit({
                  hash: sample.hash, key: 'labels', before: sample.labels, value: event.target.value ? [event.target.value] : [],
                })}>
                  <option value="">Unlabeled</option>{recipe.labels.map(label => <option key={label.id} value={label.id}>{label.name}</option>)}
                </select>}
            </td>}
            <td>{readOnly ? splitNames[sample.split] : <select aria-label={`Split for ${sample.name}`} value={sample.split} disabled={busy}
              onChange={event => edit({ hash: sample.hash, key: 'split', before: sample.split, value: event.target.value as ReviewSample['split'] })}>
              {Object.entries(splitNames).map(([split, name]) => <option key={split} value={split}>{name}</option>)}
            </select>}</td>
          </tr>)}</tbody>
        </table></div>
        {!visible.length && <small className="muted">No matching filenames.</small>}
        {pages > 1 && <div className="row-actions">
          <button className="button small" disabled={current === 1} onClick={() => setPage(current - 1)}>Previous examples</button>
          <span>{current} / {pages}</span>
          <button className="button small" disabled={current === pages} onClick={() => setPage(current + 1)}>Next examples</button>
        </div>}
      </>}
      {status && <small role="status">{status}</small>}
      {problem && <small role="alert" className="negative">{problem}</small>}
    </section>}
    {selected && kind && localImage && <Suspense fallback={<small role="status">Opening annotations…</small>}>
      <SpatialReview shared={selected} local={localImage} labels={recipe.labels} kind={kind} readOnly={readOnly} busy={busy}
        problem={spatialProblem} close={() => setSelected(undefined)} save={annotation => {
          setSpatialProblem('');
          void change(async () => {
            await patchSample({ hash: selected.hash, key: 'annotation', before: selected.annotation ?? null, value: annotation });
            setSelected(undefined);
            setStatus('Shared annotations saved.');
          }, setSpatialProblem);
        }} />
    </Suspense>}
  </details>;
}
