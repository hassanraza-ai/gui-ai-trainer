import { useCallback, useEffect, useRef, useState } from 'react';
import { clearWorkspaceData, db, forgetProject } from './db';
import { errorMessage, uid, updateDetectorModel, type Project } from '../domain';

type Update = (current: Project) => Project;
type History = { past: Project[]; future: Project[] };
type SaveState = 'loading' | 'saving' | 'saved' | 'error';
const activeKey = 'forge-active-project';

class WorkspaceConflict extends Error {
  constructor() { super('This project changed in another tab. Reload the project to continue editing the saved copy.'); }
}

const revisionOf = (project: Project) => project.saveRevision ?? project.updatedAt;

export function useWorkspace() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [saveState, setSaveState] = useState<SaveState>('loading');
  const [saveError, setSaveError] = useState('');
  const [conflicted, setConflicted] = useState(false);
  const [historyCounter, setHistoryCounter] = useState(0);
  const histories = useRef(new Map<string, History>()).current;
  const currentProjects = useRef<Project[]>([]);
  const versions = useRef(new Map<string, number>()).current;
  const pending = useRef(Promise.resolve());
  const committed = useRef(new Map<string, string>()).current;
  const active = projects.find(project => project.id === activeId);

  const replace = useCallback((project: Project) => {
    currentProjects.current = [project, ...currentProjects.current.filter(item => item.id !== project.id)];
    setProjects(currentProjects.current);
  }, []);

  useEffect(() => {
    let mounted = true;
    Promise.all([db.projects.orderBy('updatedAt').reverse().toArray(), db.preferences.get('active')]).then(([loaded, saved]) => {
      if (!mounted) return;
      for (const project of loaded) committed.set(project.id, revisionOf(project));
      const projects = loaded.map(updateDetectorModel);
      currentProjects.current = projects;
      setProjects(projects);
      let lastActive = saved?.value;
      try { lastActive = localStorage.getItem(activeKey) ?? lastActive; }
      catch { /* IndexedDB already supplied a fallback. */ }
      setActiveId(loaded.find(item => item.id === lastActive && !item.archived)?.id ?? null);
      setSaveState('saved');
    }).catch(error => {
      if (!mounted) return;
      setSaveError(errorMessage(error));
      setSaveState('error');
    });
    return () => { mounted = false; };
  }, [committed]);

  const persist = useCallback((project: Project, creating = false) => {
    const version = (versions.get(project.id) ?? 0) + 1;
    versions.set(project.id, version);
    setSaveState('saving');
    pending.current = pending.current.then(async () => {
      if (versions.get(project.id) !== version) return;
      const revision = uid();
      await db.transaction('rw', db.projects, async () => {
        const stored = await db.projects.get(project.id);
        const known = committed.get(project.id);
        if (!creating && (!stored || revisionOf(stored) !== known)) throw new WorkspaceConflict();
        await db.projects.put({ ...project, saveRevision: revision });
      });
      committed.set(project.id, revision);
      if (versions.get(project.id) === version) {
        setSaveState('saved');
        setSaveError('');
        setConflicted(false);
      }
    }).catch(error => {
      setConflicted(error instanceof WorkspaceConflict);
      setSaveError(errorMessage(error));
      setSaveState('error');
    });
    return pending.current;
  }, [committed, versions]);

  const select = useCallback((id: string | null) => {
    setActiveId(id);
    try { localStorage.setItem(activeKey, id ?? ''); }
    catch { /* Use the IndexedDB preference in restricted storage contexts. */ }
    void db.preferences.put({ key: 'active', value: id ?? '' }).catch(error => {
      setSaveError(errorMessage(error));
      setSaveState('error');
    });
  }, []);

  const save = useCallback((project: Project, creating = false) => {
    replace(project);
    return persist(project, creating);
  }, [persist, replace]);

  const update = useCallback((id: string, apply: Update, record = true) => {
    const current = currentProjects.current.find(item => item.id === id);
    if (!current) return;
    const project = apply(current);
    if (project === current) return;
    if (record) {
      const history = histories.get(id) ?? { past: [], future: [] };
      history.past = [...history.past.slice(-99), current];
      history.future = [];
      histories.set(id, history);
      setHistoryCounter(count => count + 1);
    }
    void save({ ...project, updatedAt: new Date().toISOString() });
  }, [histories, save]);

  function traverse(direction: 'undo' | 'redo') {
    if (!active) return;
    const history = histories.get(active.id);
    if (!history) return;
    const source = direction === 'undo' ? history.past : history.future;
    const destination = direction === 'undo' ? history.future : history.past;
    const item = source.pop();
    const current = currentProjects.current.find(project => project.id === active.id);
    if (!item || !current) return;
    destination.push(current);
    setHistoryCounter(count => count + 1);
    void save({ ...item, runs: current.runs, datasetSnapshots: current.datasetSnapshots, shipped: current.shipped, updatedAt: new Date().toISOString() });
  }

  async function add(project: Project) {
    await save(updateDetectorModel(project), true);
    select(project.id);
  }

  async function duplicate(project: Project) {
    const now = new Date().toISOString();
    await add({ ...structuredClone(project), id: uid(), name: `${project.name} copy`, createdAt: now, updatedAt: now, runs: [], archived: false, shipped: false });
  }

  async function remove(project: Project) {
    await pending.current;
    await forgetProject(project);
    histories.delete(project.id);
    committed.delete(project.id);
    currentProjects.current = currentProjects.current.filter(item => item.id !== project.id);
    setProjects(currentProjects.current);
    if (activeId === project.id) select(null);
  }

  async function reset() {
    await pending.current;
    await clearWorkspaceData();
    currentProjects.current = [];
    histories.clear();
    committed.clear();
    versions.clear();
    setProjects([]);
    try { localStorage.removeItem(activeKey); }
    catch { /* IndexedDB preferences were cleared with the workspace. */ }
    setActiveId(null);
    setSaveError('');
    setConflicted(false);
    setSaveState('saved');
  }

  const history = active && histories.get(active.id);
  return {
    projects, active, saveState, saveError, conflicted, select, add, update, duplicate, remove, reset, historyCounter,
    canUndo: Boolean(history && history.past.length), canRedo: Boolean(history && history.future.length),
    undo: () => traverse('undo'), redo: () => traverse('redo'),
    retry: () => active && persist(active),
  };
}
