import { useCallback, useEffect, useRef, useState } from 'react';
import { clearWorkspaceData, db, forgetProject } from './db';
import { errorMessage, uid, updateDetectorModel, type Project } from '../domain';

type Update = (current: Project) => Project;
type History = { past: Project[]; future: Project[] };
type SaveState = 'loading' | 'saving' | 'saved' | 'error';
const activeKey = 'forge-active-project';

export function useWorkspace() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [saveState, setSaveState] = useState<SaveState>('loading');
  const [saveError, setSaveError] = useState('');
  const [historyCounter, setHistoryCounter] = useState(0);
  const histories = useRef(new Map<string, History>()).current;
  const currentProjects = useRef<Project[]>([]);
  const versions = useRef(new Map<string, number>()).current;
  const pending = useRef(Promise.resolve());
  const active = projects.find(project => project.id === activeId);

  const replace = useCallback((project: Project) => {
    currentProjects.current = [project, ...currentProjects.current.filter(item => item.id !== project.id)];
    setProjects(currentProjects.current);
  }, []);

  useEffect(() => {
    let mounted = true;
    Promise.all([db.projects.orderBy('updatedAt').reverse().toArray(), db.preferences.get('active')]).then(([loaded, saved]) => {
      if (!mounted) return;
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
  }, []);

  const persist = useCallback((project: Project) => {
    const version = (versions.get(project.id) ?? 0) + 1;
    versions.set(project.id, version);
    setSaveState('saving');
    pending.current = pending.current.then(async () => {
      if (versions.get(project.id) !== version) return;
      await db.projects.put(project);
      if (versions.get(project.id) === version) {
        setSaveState('saved');
        setSaveError('');
      }
    }).catch(error => {
      setSaveError(errorMessage(error));
      setSaveState('error');
    });
    return pending.current;
  }, [versions]);

  const select = useCallback((id: string | null) => {
    setActiveId(id);
    try { localStorage.setItem(activeKey, id ?? ''); }
    catch { /* Use the IndexedDB preference in restricted storage contexts. */ }
    void db.preferences.put({ key: 'active', value: id ?? '' }).catch(error => {
      setSaveError(errorMessage(error));
      setSaveState('error');
    });
  }, []);

  const save = useCallback((project: Project) => {
    replace(project);
    return persist(project);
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
    void save({ ...item, runs: current.runs, shipped: current.shipped, updatedAt: new Date().toISOString() });
  }

  async function add(project: Project) {
    await save(updateDetectorModel(project));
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
    currentProjects.current = currentProjects.current.filter(item => item.id !== project.id);
    setProjects(currentProjects.current);
    if (activeId === project.id) select(null);
  }

  async function reset() {
    await pending.current;
    await clearWorkspaceData();
    currentProjects.current = [];
    histories.clear();
    versions.clear();
    setProjects([]);
    try { localStorage.removeItem(activeKey); }
    catch { /* IndexedDB preferences were cleared with the workspace. */ }
    setActiveId(null);
    setSaveError('');
    setSaveState('saved');
  }

  const history = active && histories.get(active.id);
  return {
    projects, active, saveState, saveError, select, add, update, duplicate, remove, reset, historyCounter,
    canUndo: Boolean(history && history.past.length), canRedo: Boolean(history && history.future.length),
    undo: () => traverse('undo'), redo: () => traverse('redo'),
    retry: () => active && persist(active),
  };
}
