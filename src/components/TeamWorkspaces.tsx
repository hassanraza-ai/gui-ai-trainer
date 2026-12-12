import { useEffect, useRef, useState } from 'react';
import SharedRunReviews, { RunReviewThread, reviewQuery, type ReviewLink } from './SharedRunReviews';
import SharedDatasetReview from './SharedDatasetReview';
import type { UpdateProject } from '../App';
import { ModelLayerStack, NumberField } from './ModelLayerStack';
import { Modal } from '../App';
import { parseRecipe } from '../data/schema';
import { createProject, errorMessage, isDetection, isPose, isSegmentation, outputSize, type ModelSpec, type Project } from '../domain';

import { inputShape, inspectModel } from '../ml/spec';

type Role = 'owner' | 'editor' | 'viewer';
type Workspace = { id: string; name: string; role: Role; recipeCount: number };
type Recipe = { id: string; name: string; created: string };
type Membership = { subject: string; role: Role };
const root = '/api/team';
const workspacePath = (id: string) => `/workspaces/${encodeURIComponent(id)}`;

class SignInRequired extends Error {}

type SharedRecipe = ReturnType<typeof parseRecipe>;
type Presence = { active: number; editing: string[] };
const recipeFields = [
  { key: 'epochs', label: 'Epochs', min: 1, max: 200, step: 1 },
  { key: 'batchSize', label: 'Batch size', min: 1, max: 128, step: 1 },
  { key: 'learningRate', label: 'Learning rate', min: 0.000001, max: 1, step: 'any' },
  { key: 'seed', label: 'Random seed', min: 0, max: 2147483600, step: 1 },
] as const;

async function request<T>(path: string, method = 'GET', value?: unknown): Promise<T> {
  const result = await fetch(root + path, {
    method, credentials: 'same-origin', cache: 'no-store',
    headers: value === undefined ? {} : { 'Content-Type': 'application/json' },
    body: value === undefined ? undefined : JSON.stringify(value),
  });
  if (result.status === 401) throw new SignInRequired();
  if (result.status === 204) return undefined as T;
  const data = await result.json().catch(() => undefined);
  if (!result.ok || data === undefined) throw new Error(data?.error ?? 'The team workspace service is unavailable.');
  return data as T;
}

function recipeFromProject(project: Project) {
  const { name, task, labels, model, config, augment, graph } = project;
  return { version: 1, name, task, labels, model, config, augment, graph };
}

function SharedSettings({ path, workspace, recipeId, role, close, project, update }: {
  path: string; workspace: string; recipeId: string; role: Role; close: () => void; project?: Project; update: UpdateProject;
}) {
  const [recipe, setRecipe] = useState<SharedRecipe>();
  const [presence, setPresence] = useState<Presence>();
  const activeField = useRef<string>(undefined);
  const [draft, setDraft] = useState<{ key: typeof recipeFields[number]['key']; before: number; value: string }>();
  const [modelDraft, setModelDraft] = useState<{ before: ModelSpec; value: ModelSpec }>();
  const [saving, setSaving] = useState(false);
  const generation = useRef(0);
  const editing = useRef(false);
  const [problem, setProblem] = useState('');
  useEffect(() => { activeField.current = modelDraft ? 'model' : draft?.key; }, [modelDraft, draft?.key]);
  useEffect(() => {
    let active = true;
    let pending = false;
    async function refresh() {
      if (pending || editing.current) return;
      pending = true;
      const current = generation.current;
      try {
        const response = await request<{ recipe: unknown; presence: Presence }>(
          path.replace('/recipes/', '/presence/'), 'POST', { field: activeField.current },
        );
        if (active && generation.current === current) {
          setRecipe(parseRecipe(response.recipe));
          setPresence(response.presence);
        }
      } catch (error) {
        if (active && generation.current === current) setProblem(error instanceof SignInRequired ? 'Sign in again to refresh this recipe.' : errorMessage(error));
      } finally { pending = false; }
    }
    void refresh();
    const timer = window.setInterval(() => { void refresh(); }, 3000);
    return () => { active = false; window.clearInterval(timer); };
  }, [path]);

  async function save(key: 'model' | 'settings') {
    if (editing.current) return;
    const modelPatch = key === 'model';
    const patch = modelPatch
      ? modelDraft && { key: 'model', ...modelDraft }
      : draft && draft.value.trim() && { ...draft, value: Number(draft.value) };
    if (!patch) return;
    editing.current = true;
    generation.current++;
    setSaving(true);
    setProblem('');
    try {
      const response = await fetch(root + path, {
        method: 'PATCH', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      const payload = await response.json().catch(() => ({}));
      if (payload.recipe) setRecipe(parseRecipe(payload.recipe));
      if (!response.ok) {
        if (response.status === 409 && !modelPatch) setDraft(undefined);
        throw new Error(payload.error ?? 'The shared recipe could not be saved.');
      }
      if (modelPatch) setModelDraft(undefined);
      else setDraft(undefined);
    } catch (error) { setProblem(errorMessage(error)); }
    finally { editing.current = false; setSaving(false); }
  }

  const model = modelDraft?.value ?? recipe?.model;
  const localTable = recipe?.task === 'tabular-classification' || recipe?.task === 'tabular-regression';
  const shape = recipe && model ? inputShape({ task: recipe.task, model, columns: [], target: '' }) : [];
  const spatial = recipe && (isDetection(recipe.task) ? 'detection' : isSegmentation(recipe.task) ? 'segmentation' : undefined);
  const estimate = recipe && model && !localTable
    ? inspectModel(model, shape, outputSize(recipe.task, recipe.labels), recipe.config.batchSize, spatial)
    : undefined;
  function changeModel(value: ModelSpec) {
    const before = modelDraft?.before ?? recipe?.model;
    if (before) setModelDraft(JSON.stringify(before) === JSON.stringify(value) ? undefined : { before, value });
  }

  const editingFields = recipeFields.filter(item => presence?.editing.includes(item.key)).map<string>(item => item.label);
  if (presence?.editing.includes('model')) editingFields.push('Model architecture');
  return <section className="panel padding form-stack" aria-label="Shared recipe settings">
    <div className="section-title"><h3>{recipe?.name ?? 'Shared settings'}</h3><button className="button small" onClick={close}>Close settings</button></div>
    {presence && <small role="status" className="muted">
      {presence.active === 0 ? 'Only you are active' : `${presence.active} ${presence.active === 1 ? 'collaborator' : 'collaborators'} active`}
      {editingFields.length > 0 ? ` · Editing ${editingFields.join(', ')}` : ''}
    </small>}
    {recipe && <form className="form-stack" onSubmit={event => { event.preventDefault(); void save('settings'); }}>
      <div className="field-grid">{recipeFields.map(({ key, label, min, max, step }) => <label className="field" key={key}>{label}
        <input type="number" min={min} max={max} step={step} required readOnly={role === 'viewer'} disabled={saving || Boolean(draft && draft.key !== key)}
          value={draft?.key === key ? draft.value : recipe.config[key]} onChange={event => setDraft({
            key, before: draft?.key === key ? draft.before : recipe.config[key], value: event.target.value,
          })} />
      </label>)}</div>
      {role !== 'viewer' && <div className="row-actions">
        <button className="button primary" disabled={!draft || saving}>Save shared setting</button>
        <button type="button" className="button" disabled={!draft || saving} onClick={() => setDraft(undefined)}>Discard edit</button>
      </div>}
    </form>}
    {recipe && model && <details>
      <summary>Model architecture</summary>
      <fieldset className="layer-fieldset form-stack top-gap" aria-label="Shared model architecture" disabled={saving}>
        <label>Model name<input value={model.name} maxLength={100} readOnly={role === 'viewer'}
          onChange={event => changeModel({ ...model, name: event.target.value })} /></label>
        {(recipe.task === 'image-classification' || recipe.task === 'image-multilabel') && !model.backbone && role !== 'viewer' &&
          <NumberField label="Square input (px)" value={model.imageSize} min={16} max={160} update={imageSize => changeModel({ ...model, imageSize })} />}
        {model.backbone && <small>Frozen backbone · {model.backbone}</small>}
        {localTable && <small>Forge checks feature dimensions when you open the recipe with a dataset.</small>}
        {estimate?.error && !isPose(recipe.task) && <p className="muted">{estimate.error}</p>}
        <ModelLayerStack model={model} input={shape} steps={estimate?.steps}
          onLayers={role === 'viewer' ? undefined : layers => changeModel({ ...model, layers })} />
        {role !== 'viewer' && <div className="row-actions">
          <button className="button primary" disabled={!modelDraft || !model.name.trim()} onClick={() => { void save('model'); }}>Save shared model</button>
          <button className="button" disabled={!modelDraft} onClick={() => { setModelDraft(undefined); setProblem(''); }}>Discard model edits</button>
        </div>}
      </fieldset>
    </details>}
    {recipe && <SharedDatasetReview path={path.replace('/recipes/', '/reviews/')}
      recipe={recipe} project={project} update={update} readOnly={role === 'viewer'} request={request} />}
    {recipe && <SharedRunReviews workspace={workspace} recipe={recipeId}
      project={project?.task === recipe.task ? project : undefined} readOnly={role === 'viewer'} request={request} />}
    {problem && <small className="negative" role="alert">{problem}</small>}
  </section>;
}

export default function TeamWorkspaces({ project, update, open, close, review }: {
  project?: Project; review?: ReviewLink; update: UpdateProject; open: (project: Project) => Promise<void>; close: () => void;
}) {
  const [linkedRun, setLinkedRun] = useState(review);
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [active, setActive] = useState('');
  const [editing, setEditing] = useState('');
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [memberships, setMemberships] = useState<Membership[]>([]);
  const [quota, setQuota] = useState(0);
  const [name, setName] = useState('');
  const [code, setCode] = useState('');
  const [inviteRole, setInviteRole] = useState<Exclude<Role, 'owner'>>('viewer');
  const [invite, setInvite] = useState('');
  const [busy, setBusy] = useState(false);
  const [signedIn, setSignedIn] = useState(true);
  const [error, setError] = useState('');
  const [confirm, setConfirm] = useState('');
  const workspace = workspaces.find(item => item.id === active);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError('');
    try { await action(); }
    catch (cause) {
      if (cause instanceof SignInRequired) setSignedIn(false);
      else setError(errorMessage(cause));
    } finally { setBusy(false); }
  }

  async function refresh(selected = active) {
    const result = await request<{ workspaces: Workspace[]; recipeLimit: number }>('/workspaces');
    const current = result.workspaces.find(item => item.id === selected) ?? result.workspaces[0];
    const path = current && workspacePath(current.id);
    const [saved, members] = path ? await Promise.all([
      request<Recipe[]>(path + '/recipes'),
      current.role === 'owner' ? request<Membership[]>(path + '/members') : Promise.resolve([]),
    ]) : [[], []];
    setWorkspaces(result.workspaces);
    setActive(current?.id ?? '');
    setQuota(result.recipeLimit);
    setRecipes(saved);
    setMemberships(members);
  }

  useEffect(() => { void run(() => refresh(review?.workspace ?? '')); }, []);

  return <Modal title="Team workspaces" close={close}>
    {!signedIn ? <div className="form-stack"><p>Sign in with your organization’s identity provider to open shared recipes.</p>
      <a className="button primary" href={`/oauth2/start?rd=${encodeURIComponent(linkedRun ? '/?' + reviewQuery(linkedRun) : '/?team=1')}`}>Sign in with SSO</a>
    </div> : <div className="form-stack">
      {linkedRun && <RunReviewThread link={linkedRun} request={request} close={() => setLinkedRun(undefined)} />}
      <div className="field-grid">
        <form className="form-stack" onSubmit={event => { event.preventDefault(); void run(async () => {
          const created = await request<Workspace>('/workspaces', 'POST', { name });
          setName('');
          await refresh(created.id);
        }); }}>
          <label>Workspace name<input value={name} onChange={event => setName(event.target.value)} required maxLength={80} /></label>
          <button className="button" disabled={busy || !name.trim()}>Create workspace</button>
        </form>
        <form className="form-stack" onSubmit={event => { event.preventDefault(); void run(async () => {
          const joined = await request<{ id: string }>('/join', 'POST', { code });
          setCode('');
          await refresh(joined.id);
        }); }}>
          <label>Invite code<input value={code} onChange={event => setCode(event.target.value)} required maxLength={48} /></label>
          <button className="button" disabled={busy || code.trim().length !== 48}>Join workspace</button>
        </form>
      </div>
      {workspace && <>
        <label>Workspace<select aria-label="Workspace" value={active} disabled={busy} onChange={event => {
          const selected = event.target.value;
          setInvite('');
          setEditing('');
          setConfirm('');
          void run(() => refresh(selected));
        }}>{workspaces.map(item => <option key={item.id} value={item.id}>{item.name} · {item.role}</option>)}</select></label>
        <section className="form-stack" aria-label="Shared recipes">
          <div className="section-title"><h3>Shared recipes</h3><small>{workspace.recipeCount} / {quota}</small></div>
          {project && workspace.role !== 'viewer' && <button className="button primary" disabled={busy || workspace.recipeCount >= quota} onClick={() => {
            void run(async () => {
              await request(workspacePath(active) + '/recipes', 'POST', recipeFromProject(project));
              await refresh();
            });
          }}>Share current project recipe</button>}
          {recipes.length ? <ul className="health-list">{recipes.map(recipe => <li key={recipe.id}>
            <span>{recipe.name}</span>
            <div className="row-actions"><button className="button small" disabled={busy} onClick={() => setEditing(recipe.id)}>Shared settings</button>
            <button className="button small" disabled={busy} onClick={() => { void run(async () => {
              const stored = parseRecipe(await request(workspacePath(active) + '/recipes/' + recipe.id));
              const { name, task, labels, model, config, graph, augment } = stored;
              await open({ ...createProject(name, task), labels, model, config, graph, augment });
            }); }}>Open copy</button>
            {workspace.role === 'owner' && <button className="button small" disabled={busy} onClick={() => {
              const path = workspacePath(active) + '/recipes/' + recipe.id;
              if (confirm !== recipe.id) { setConfirm(recipe.id); return; }
              void run(async () => { await request(path, 'DELETE'); setConfirm(''); setEditing(''); await refresh(); });
            }}>{confirm === recipe.id ? 'Confirm removal' : 'Remove'}</button>}</div>
          </li>)}</ul> : <p className="muted">No recipes have been shared here.</p>}
          {editing && <SharedSettings key={editing} workspace={active} recipeId={editing} project={project} update={update} path={workspacePath(active) + '/recipes/' + editing} role={workspace.role} close={() => setEditing('')} />}
        </section>
        {workspace.role === 'owner' && <section className="form-stack" aria-label="Workspace membership">
          <h3>Members</h3>
          <ul className="health-list">{memberships.map(member => <li key={member.subject}>
            <span>{member.subject} · {member.role}</span>
            {member.role !== 'owner' && <button className="button small" disabled={busy} onClick={() => {
              if (confirm !== member.subject) { setConfirm(member.subject); return; }
              void run(async () => {
                await request(workspacePath(active) + '/members', 'DELETE', { subject: member.subject });
                setConfirm('');
                await refresh();
              });
            }}>{confirm === member.subject ? 'Confirm removal' : 'Remove'}</button>}
          </li>)}</ul>
          <label>Invite role<select aria-label="Invite role" value={inviteRole} onChange={event => setInviteRole(event.target.value as typeof inviteRole)}>
            <option value="viewer">Viewer</option><option value="editor">Editor</option>
          </select></label>
          <button className="button" disabled={busy} onClick={() => { void run(async () => {
            const created = await request<{ code: string }>(workspacePath(active) + '/invites', 'POST', { role: inviteRole });
            setInvite(created.code);
          }); }}>Create one-time invite</button>
          {invite && <label>Invite code expires in 24 hours<input readOnly value={invite} onFocus={event => event.target.select()} /></label>}
          <button className="button danger" disabled={busy} onClick={() => {
            if (confirm !== active) { setConfirm(active); return; }
            void run(async () => { await request(workspacePath(active), 'DELETE'); setConfirm(''); setInvite(''); await refresh(''); });
          }}>{confirm === active ? 'Confirm workspace deletion' : 'Delete workspace'}</button>
        </section>}
      </>}
      {busy && <p role="status" className="muted">Updating team workspaces…</p>}
      {error && <p role="alert" className="negative">{error}</p>}
      <a className="text-button" href="/oauth2/sign_out?rd=%2F">Sign out of Forge</a>
    </div>}
  </Modal>;
}
