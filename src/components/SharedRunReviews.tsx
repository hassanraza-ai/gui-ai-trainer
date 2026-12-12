import { useEffect, useState } from 'react';
import { summarizeRun, type RunComment, type RunReview } from '../data/run-review';
import { errorMessage, type Project } from '../domain';

export type RequestTeam = <T>(path: string, method?: string, value?: unknown) => Promise<T>;
export type ReviewLink = { workspace: string; run: string };
export const reviewQuery = ({ workspace, run }: ReviewLink) =>
  new URLSearchParams({ team: '1', workspace, run }).toString();

type Thread = { run: RunReview; comments: RunComment[] };
const format = (value: number | null) => value === null ? '—' : value.toPrecision(4);

export function RunReviewThread({ link, request, close }: { link: ReviewLink; request: RequestTeam; close: () => void }) {
  const [thread, setThread] = useState<Thread>();
  const [text, setText] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);
  const [remove, setRemove] = useState('');
  const path = `/workspaces/${link.workspace}/comments/${link.run}`;
  const reviewLink = new URL('?' + reviewQuery(link), document.baseURI).href;

  useEffect(() => {
    let alive = true;
    let pending = false;
    async function refresh() {
      if (pending) return;
      pending = true;
      try {
        const result = await request<Thread>(path);
        if (alive) setThread(result);
      } catch (cause) {
        if (alive) setError(errorMessage(cause));
      } finally { pending = false; }
    }
    void refresh();
    const timer = busy ? undefined : window.setInterval(() => { void refresh(); }, 3000);
    return () => { alive = false; window.clearInterval(timer); };
  }, [request, path, busy]);

  async function change(action: () => Promise<void>) {
    if (busy) return;
    setError('');
    setBusy(true);
    try { await action(); }
    catch (cause) { setError(errorMessage(cause)); }
    finally { setBusy(false); }
  }
  const run = thread?.run;

  return <section className="form-stack panel padding" aria-label="Run review">
    <div className="section-title"><h3>{run?.name ?? 'Run review'}</h3><button className="button small" onClick={close}>Close review</button></div>
    {run && <>
      <p>{run.model} · Checkpoint {run.epoch}</p>
      {run.metric && <dl className="shortcuts">
        <div><dt>Training loss</dt><dd>{format(run.metric.loss)}</dd></div>
        <div><dt>Validation loss</dt><dd>{format(run.metric.valLoss)}</dd></div>
      </dl>}
      <label>Review link<input readOnly value={reviewLink} onFocus={event => event.target.select()} /></label>
      <button className="button small" onClick={() => {
        void navigator.clipboard.writeText(reviewLink).then(() => setNotice('Review link copied.')).catch(() => setNotice('Select and copy the review link.'));
      }}>Copy review link</button>
      {notice && <small role="status">{notice}</small>}
      {thread.comments.length > 0 && <ul className="review-comments" aria-label="Run comments">
        {thread.comments.map(comment => <li key={comment.id} className="panel padding">
          <div className="section-title"><strong>{comment.author}</strong>
            <time dateTime={comment.created}>{new Date(comment.created).toLocaleString()}</time></div>
          <p>{comment.text}</p>
          {comment.canDelete && <div className="row-actions top-gap">
            <button className="button small" disabled={busy} onClick={() => {
              if (remove !== comment.id) { setRemove(comment.id); return; }
              void change(async () => {
                await request(path, 'DELETE', { id: comment.id });
                setRemove('');
              });
            }}>{remove === comment.id ? 'Confirm removal' : 'Remove comment'}</button>
            {remove === comment.id && <button className="button small" onClick={() => setRemove('')}>Keep comment</button>}
          </div>}
        </li>)}
      </ul>}
      <form className="form-stack" onSubmit={event => {
        event.preventDefault();
        const message = text.trim();
        if (message) void change(async () => { await request(path, 'POST', { text: message }); setText(''); });
      }}>
        <label>Comment<textarea rows={3} required maxLength={2000} value={text} onChange={event => setText(event.target.value)} /></label>
        <button className="button small primary" disabled={!text.trim() || busy}>Post comment</button>
      </form>
    </>}
    {error && <p role="alert" className="negative">{error}</p>}
  </section>;
}

export default function SharedRunReviews({ workspace, recipe, project, readOnly, request }: {
  workspace: string; recipe: string; project?: Project; readOnly: boolean; request: RequestTeam;
}) {
  const [active, setActive] = useState('');
  const [isOpen, setIsOpen] = useState(false);
  const [runs, setRuns] = useState<RunReview[]>();
  const [selected, select] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const path = `/workspaces/${workspace}/runs/${recipe}`;
  const checkpoints = project?.runs.filter(run => run.checkpoint && run.status === 'completed') ?? [];
  const selectedRun = checkpoints.find(run => run.id === selected) ?? checkpoints[0];

  useEffect(() => {
    if (!isOpen) return;
    let alive = true;
    void request<{ runs: RunReview[] }>(path).then(result => { if (alive) setRuns(result.runs); })
      .catch(cause => { if (alive) setError(errorMessage(cause)); });
    return () => { alive = false; };
  }, [path, isOpen, request, busy]);

  async function publish() {
    if (busy || !selectedRun) return;
    setBusy(true);
    setError('');
    try {
      const summary = summarizeRun(selectedRun);
      const { id } = await request<{ id: string }>(path, 'POST', { source: `${selectedRun.id}:${summary.epoch}`, summary });
      setActive(id);
    } catch (cause) { setError(errorMessage(cause)); }
    finally { setBusy(false); }
  }

  return <details onToggle={event => setIsOpen(event.currentTarget.open)}>
    <summary>Run reviews</summary>
    {isOpen && <div className="form-stack top-gap">
      {!readOnly && selectedRun && <>
        <label>Local checkpoint<select value={selectedRun.id} onChange={event => select(event.target.value)}>
          {checkpoints.map(run => <option key={run.id} value={run.id}>{run.name} · Epoch {run.bestEpoch ?? run.checkpoint}</option>)}
        </select></label>
        <p className="muted">Share the run name, model name, checkpoint number, and metrics with this team.</p>
        <button className="button small" disabled={busy} onClick={() => { void publish(); }}>Share checkpoint summary</button>
      </>}
      {runs?.length ? <ul className="health-list">{runs.map(run => <li key={run.id}>
        <span>{run.name} · Epoch {run.epoch}</span>
        <button className="button small" onClick={() => setActive(run.id)}>Open review</button>
      </li>)}</ul> : runs && <small className="muted">No checkpoints have been shared.</small>}
      {active && <RunReviewThread key={active} link={{ workspace, run: active }} request={request} close={() => setActive('')} />}
      {error && <p role="alert" className="negative">{error}</p>}
    </div>}
  </details>;
}
