import { useEffect, useState } from 'react';
import { Modal } from '../App';
import { parseRecipe } from '../data/schema';
import { createProject, errorMessage, type Project } from '../domain';

type Role = 'owner' | 'editor' | 'viewer';
type Workspace = { id: string; name: string; role: Role; recipeCount: number };
type Recipe = { id: string; name: string; created: string };
type Membership = { subject: string; role: Role };
const root = '/api/team';
const workspacePath = (id: string) => `/workspaces/${encodeURIComponent(id)}`;

class SignInRequired extends Error {}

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

export default function TeamWorkspaces({ project, open, close }: {
  project?: Project; open: (project: Project) => Promise<void>; close: () => void;
}) {
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [active, setActive] = useState('');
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

  useEffect(() => { void run(() => refresh('')); }, []);

  return <Modal title="Team workspaces" close={close}>
    {!signedIn ? <div className="form-stack"><p>Sign in with your organization’s identity provider to open shared recipes.</p>
      <a className="button primary" href="/oauth2/start?rd=%2F%3Fteam%3D1">Sign in with SSO</a>
    </div> : <div className="form-stack">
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
            <div className="row-actions"><button className="button small" disabled={busy} onClick={() => { void run(async () => {
              const stored = parseRecipe(await request(workspacePath(active) + '/recipes/' + recipe.id));
              const { name, task, labels, model, config, graph, augment } = stored;
              await open({ ...createProject(name, task), labels, model, config, graph, augment });
            }); }}>Open copy</button>
            {workspace.role === 'owner' && <button className="button small" disabled={busy} onClick={() => {
              const path = workspacePath(active) + '/recipes/' + recipe.id;
              if (confirm !== recipe.id) { setConfirm(recipe.id); return; }
              void run(async () => { await request(path, 'DELETE'); setConfirm(''); await refresh(); });
            }}>{confirm === recipe.id ? 'Confirm removal' : 'Remove'}</button>}</div>
          </li>)}</ul> : <p className="muted">No recipes have been shared here.</p>}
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
