import { createElement, lazy, Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import {
  Activity, ArrowDownToLine, ArrowLeft, ArrowRight, Box, ChartNoAxesCombined, Check, ChevronDown, ChevronRight,
  CircleHelp, Gamepad2, Command, Database, FolderOpen, HardDrive, FileUp, House, Layers3, Menu, Moon, PanelLeftClose,
  Play, Plus, Redo2, Shapes, Grid2X2, Tags, Flower2, Zap, AudioLines, ScanLine, Settings2, Sun, Terminal, Text, Undo2, X,
} from 'lucide-react';
import { createProject, errorMessage, formatBytes, modeLabels, taskNames, type Mode, type Project, type Task } from './domain';
import { useWorkspace } from './data/workspace';
import { Guide, helpPages } from './components/Guide';
import { useTrainingSession } from './ml/session';
import { projectFromTemplate, templates, type Template } from './data/templates';

const Vision = lazy(() => import('./vision/Vision'));
const GameLab = lazy(() => import('./games/GameLab'));
const FileInspector = lazy(() => import('./components/FileInspector'));
const DataStudio = lazy(() => import('./components/DataStudio'));
const ModelBuilder = lazy(() => import('./components/ModelBuilder'));
const TrainStudio = lazy(() => import('./components/TrainStudio'));
const EvaluateStudio = lazy(() => import('./components/EvaluateStudio'));
const PlayStudio = lazy(() => import('./components/PlayStudio'));
const ShipStudio = lazy(() => import('./components/ShipStudio'));
const ExtensionCatalog = lazy(() => import('./components/ExtensionCatalog').then(module => ({ default: module.ExtensionCatalog })));
const GitHubDialog = lazy(() => import('./components/GitHubDialog').then(module => ({ default: module.GitHubDialog })));
const HubDialog = lazy(() => import('./components/HubDialog').then(module => ({ default: module.HubDialog })));
const ReinforcementLab = lazy(() => import('./components/ReinforcementLab').then(module => ({ default: module.ReinforcementLab })));
const LoraLab = lazy(() => import('./components/LoraLab').then(module => ({ default: module.LoraLab })));
const TeamWorkspaces = lazy(() => import('./components/TeamWorkspaces'));
const Lessons = lazy(() => import('./components/Lessons'));
const Classroom = lazy(() => import('./components/Classroom'));
const Marketplace = lazy(() => import('./components/Marketplace'));
const marketplaceEnabled = import.meta.env.VITE_FORGE_MARKETPLACE === '1';
const teamsEnabled = import.meta.env.VITE_FORGE_TEAMS === '1';
const templateIcons = { shapes: Shapes, textures: Grid2X2, badges: Tags, flowers: Flower2, energy: Zap, tones: AudioLines, topics: Text };

export const modeIcons = {
  design: Layers3, data: Database, train: Activity, evaluate: ChartNoAxesCombined, play: ScanLine, ship: ArrowDownToLine,
};
const modes = Object.keys(modeLabels) as Mode[];
type Theme = 'dark' | 'light' | 'contrast';
export type UpdateProject = (apply: (project: Project) => Project, history?: boolean) => void;
export type Log = (message: string, level?: 'info' | 'error' | 'success') => void;

export function Modal({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    element.showModal();
    if (!matchMedia('(pointer: coarse)').matches) {
      const input = element.querySelector<HTMLElement>('[data-initial-focus]') ?? element.querySelector<HTMLElement>('input:not([type=hidden])');
      input?.scrollIntoView({ block: 'nearest' });
      input?.focus({ preventScroll: true });
    }
    return () => { if (element.open) element.close(); };
  }, []);
  return <dialog ref={ref} className="modal" aria-label={title} onCancel={event => { event.preventDefault(); close(); }}
    onClick={event => {
      if (event.target !== event.currentTarget) return;
      const rect = event.currentTarget.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) close();
    }}>
    <div className="modal-title"><h2>{title}</h2><button type="button" className="icon-button" aria-label="Close dialog" onClick={close}><X size={18} /></button></div>
    {children}
  </dialog>;
}

export function Empty({ icon, title, description, action }: { icon: ReactNode; title: string; description: string; action?: ReactNode }) {
  return <div className="empty"><div className="empty-icon">{icon}</div><h3>{title}</h3><p>{description}</p>{action}</div>;
}

function CreateDialog({ close, create }: { close: () => void; create: (project: Project) => Promise<void> }) {
  const [task, setTask] = useState<Task>('image-classification');
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [busy, setBusy] = useState(false);
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    try { await create(createProject(name.trim(), task, description.trim())); close(); }
    finally { setBusy(false); }
  }
  return <Modal title="New project" close={close}>
    <form onSubmit={submit} className="form-stack">
      <label>Project name<input autoFocus required value={name} maxLength={80} placeholder="e.g. Leaf classifier" onChange={event => setName(event.target.value)} /></label>
      <label>Task<select value={task} onChange={event => setTask(event.target.value as Task)}>{Object.entries(taskNames).map(([id, label]) => <option key={id} value={id}>{label}</option>)}</select></label>
      <label>Description <span className="muted">(optional)</span><textarea rows={2} maxLength={500} value={description} onChange={event => setDescription(event.target.value)} /></label>
      <button className="button primary" disabled={busy}><Plus size={16} /> Create project</button>
    </form>
  </Modal>;
}

function StorageSettings({ canClear, canExport, clear, log }: { canClear: boolean; canExport: boolean; clear: () => void; log: Log }) {
  const [estimate, setEstimate] = useState<StorageEstimate>();
  const [persistent, setPersistent] = useState(false);
  const [exportStatus, setExportStatus] = useState('');
  const exportTask = useRef<AbortController | null>(null);
  useEffect(() => {
    let ready = true;
    void navigator.storage?.estimate().then(value => { if (ready) setEstimate(value); }).catch(() => undefined);
    void navigator.storage?.persisted().then(value => { if (ready) setPersistent(value); }).catch(() => undefined);
    return () => { ready = false; exportTask.current?.abort(); };
  }, []);

  async function downloadWorkspace() {
    if (exportTask.current) return;
    const task = new AbortController();
    exportTask.current = task;
    setExportStatus('Preparing workspace export…');
    try {
      const [{ exportWorkspace }, { download }] = await Promise.all([import('./data/workspace-export'), import('./data/download')]);
      const backup = await exportWorkspace(setExportStatus, task.signal);
      task.signal.throwIfAborted();
      download(backup, 'forge-workspace.zip');
      log('Workspace export downloaded.', 'success');
    } catch (error) {
      if (!task.signal.aborted) log(errorMessage(error), 'error');
    } finally {
      exportTask.current = null;
      if (!task.signal.aborted) setExportStatus('');
    }
  }
  return <section className="form-stack help-section">
    <h3>Local storage</h3>
    {estimate?.usage !== undefined && estimate.quota !== undefined && <p className="muted">{formatBytes(estimate.usage)} used out of an estimated {formatBytes(estimate.quota)} for this site.</p>}
    <p className="muted">{persistent ? 'This browser has granted persistent storage.' : 'Back up important projects before clearing browser storage.'}</p>
    <div className="row-actions storage-actions">
      {!persistent && navigator.storage?.persist && <button className="button small" onClick={() => {
        void navigator.storage.persist().then(value => {
          setPersistent(value);
          if (!value) log('This browser manages storage automatically. Download a backup for important projects.', 'info');
        }).catch(error => log(errorMessage(error), 'error'));
      }}>Request persistent storage</button>}
      <button className="button small" disabled={!canExport || Boolean(exportStatus)} onClick={() => { void downloadWorkspace(); }}>Export workspace data</button>
      <button className="button small danger" disabled={!canClear || Boolean(exportStatus)} onClick={clear}>Clear workspace data</button>
    </div>
    {exportStatus && <p className="muted" role="status">{exportStatus}</p>}
  </section>;
}

export function App() {
  const ws = useWorkspace();
  const project = ws.active;
  const [mode, setMode] = useState<Mode>('design');
  const [teamReview, setTeamReview] = useState<{ workspace: string; run: string }>();
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = localStorage.getItem('forge-theme');
    return saved === 'light' || saved === 'contrast' ? saved : 'dark';
  });
  const [dialog, setDialog] = useState<'vision' | 'games' | 'inspect-file' | 'create' | 'settings' | 'help' | 'palette' | 'hub' | 'github-import' | 'extensions' | 'reinforcement' | 'lora' | 'team' | 'marketplace' | 'classroom' | 'lessons' | keyof typeof helpPages | null>(location.hash === '#vision' ? 'vision' : location.hash === '#games' ? 'games' : null);
  const [query, setQuery] = useState('');
  const [sidebar, setSidebar] = useState(true);
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [logLevel, setLogLevel] = useState('all');
  const [showArchive, setShowArchive] = useState(false);
  const [logs, setLogs] = useState<{ message: string; level: string; at: string }[]>([]);
  const visibleLogs = logLevel === 'all' ? logs : logs.filter(entry => entry.level === logLevel);
  const [error, setError] = useState('');
  const [remove, setRemove] = useState<Project>();
  const [clearData, setClearData] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [building, setBuilding] = useState<string>();
  const starting = useRef(false);
  const importInput = useRef<HTMLInputElement>(null);
  const [importStatus, setImportStatus] = useState('');
  const [assignment, setAssignment] = useState(() => location.hash.startsWith('#assignment=') ? location.hash.slice(12) : '');
  const [recipe, setRecipe] = useState(() => location.hash.startsWith('#recipe=') ? location.hash.slice(8) : '');
  useEffect(() => {
    const changed = () => {
      if (location.hash === '#vision') setDialog('vision');
      if (location.hash === '#games') setDialog('games');
      setRecipe(location.hash.startsWith('#recipe=') ? location.hash.slice(8) : '');
      setAssignment(location.hash.startsWith('#assignment=') ? location.hash.slice(12) : '');
    };
    window.addEventListener('hashchange', changed);
    return () => window.removeEventListener('hashchange', changed);
  }, []);
  useEffect(() => {
    const url = new URL(location.href);
    if (teamsEnabled && url.searchParams.has('team')) {
      const workspace = url.searchParams.get('workspace');
      const run = url.searchParams.get('run');
      const id = /^[\da-f]{8}-[\da-f]{4}-[\da-f]{4}-[\da-f]{4}-[\da-f]{12}$/;
      if (workspace && run && id.test(workspace) && id.test(run)) setTeamReview({ workspace, run });
      for (const key of ['team', 'workspace', 'run']) url.searchParams.delete(key);
      setDialog('team');
    } else if (marketplaceEnabled && url.searchParams.has('marketplace')) {
      url.searchParams.delete('marketplace');
      setDialog('marketplace');
    } else return;
    history.replaceState(history.state, '', url);
  }, []);
  function dismissRecipe() {
    history.replaceState(history.state, '', location.pathname + location.search);
    setRecipe('');
  }
  async function importProject(file: File) {
    if (starting.current) return;
    starting.current = true;
    setImportStatus('Reading project backup…');
    try {
      const { importBundle } = await import('./data/bundle');
      const imported = await importBundle(file, setImportStatus);
      await ws.add(imported);
      show('design');
      log(`Restored ${imported.name} from backup.`, 'success');
    } catch (error) { log(errorMessage(error), 'error'); }
    finally { starting.current = false; setImportStatus(''); }
  }

  const log: Log = (message, level = 'info') => {
    setLogs(previous => [...previous.slice(-149), { message, level, at: new Date().toLocaleTimeString() }]);
    if (level === 'error') setError(message);
  };
  const training = useTrainingSession(ws.update, log);
  const update: UpdateProject = (apply, history) => {
    if (project) ws.update(project.id, apply, history);
  };
  const show = (next: Mode) => {
    if (next === 'design' && project?.guided && !project.modelReviewed) update(value => ({ ...value, modelReviewed: true }), false);
    setMode(next);
    if (window.matchMedia('(max-width: 570px)').matches) window.scrollTo({ top: 0 });
  };
  const open = (id: string) => { ws.select(id); show('design'); };
  const goHome = () => {
    ws.select(null);
    if (window.matchMedia('(max-width: 570px)').matches) window.scrollTo({ top: 0 });
  };
  const close = () => setDialog(null);
  async function openTemplate(template: Template) {
    if (starting.current) return;
    starting.current = true;
    setBuilding(template.id);
    try {
      await ws.add(await projectFromTemplate(template));
      show('data');
      log(`${template.name} is ready to train.`, 'success');
    } catch (error) { log(errorMessage(error), 'error'); }
    finally { setBuilding(undefined); starting.current = false; }
  }

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('forge-theme', theme);
  }, [theme]);

  useEffect(() => {
    const handle = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setQuery('');
        setDialog('palette');
        return;
      }
      if (event.target instanceof HTMLElement && (['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(event.target.tagName) || event.target.isContentEditable)) return;
      if (dialog || remove || event.altKey) return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') {
        event.preventDefault();
        if (event.shiftKey) ws.redo(); else ws.undo();
        return;
      }
      if (event.ctrlKey || event.metaKey) return;
      if (event.key === '?') setDialog('help');
      if (project && event.key.toLowerCase() === 'r' && !training.context) {
        show('train');
        void training.start(project);
      }
      if (project && event.code === 'Space' && training.context?.projectId === project.id && ['running', 'paused'].includes(training.context.status)) {
        event.preventDefault();
        training.control(training.context.status === 'paused' ? 'resume' : 'pause');
      }
      if (project && /^[1-6]$/.test(event.key)) show(modes[Number(event.key) - 1]);
    };
    window.addEventListener('keydown', handle);
    return () => window.removeEventListener('keydown', handle);
  });

  const commands = [
    { name: 'New project', icon: Plus, action: () => setDialog('create') },
    { name: 'Import project backup', icon: FileUp, action: () => { close(); importInput.current?.click(); } },
    { name: 'Import from Hugging Face', icon: FileUp, action: () => setDialog('hub') },
    { name: 'Import a GitHub experiment', icon: FileUp, action: () => setDialog('github-import') },
    ...(marketplaceEnabled ? [{ name: 'Template marketplace', icon: Box, action: () => setDialog('marketplace') }] : []),
    ...(teamsEnabled ? [{ name: 'Team workspaces', icon: FolderOpen, action: () => setDialog('team') }] : []),
    { name: 'Guided lessons', icon: CircleHelp, action: () => setDialog('lessons') },
    { name: 'Classroom', icon: Layers3, action: () => setDialog('classroom') },
    { name: 'Inspect model file', icon: Box, action: () => setDialog('inspect-file') },
    { name: 'LoRA fine-tuning', icon: Text, action: () => setDialog('lora') },
    { name: 'Vision Trainer', icon: ScanLine, action: () => setDialog('vision') },
    { name: 'Game Lab', icon: Gamepad2, action: () => setDialog('games') },
    { name: 'Grid-world lab', icon: Grid2X2, action: () => setDialog('reinforcement') },
    { name: 'Forge extensions', icon: Box, action: () => setDialog('extensions') },
    { name: 'Workspace home', icon: House, action: () => { close(); goHome(); } },
    { name: 'Settings', icon: Settings2, action: () => setDialog('settings') },
    { name: 'Glossary', icon: CircleHelp, action: () => setDialog('glossary') },
    { name: 'Keyboard shortcuts', icon: CircleHelp, action: () => setDialog('help') },
    ...project ? modes.map(item => ({ name: `Go to ${modeLabels[item]}`, icon: modeIcons[item], action: () => { close(); show(item); } })) : [],
  ].filter(command => command.name.toLowerCase().includes(query.toLowerCase()));

  const recent = useMemo(() => ws.projects.filter(item => Boolean(item.archived) === showArchive), [ws.projects, showArchive]);
  const isBusy = ws.saveState === 'loading';

  return <div className="app-shell">
    <input type="file" ref={importInput} hidden accept=".forja,.zip,application/zip" onChange={event => {
      const file = event.target.files?.[0];
      event.target.value = '';
      if (file) void importProject(file);
    }} />
    <a href="#main" className="skip-link">Skip to content</a>
    <header className="topbar">
      <button className="wordmark" onClick={goHome} aria-label="Forge workspace"><span className="brand-icon"><img src={`${import.meta.env.BASE_URL}forge.svg`} alt="" /></span><strong>forge<span>.</span></strong></button>
      <div className="top-separator" />
      {project ? <button className="project-switch" onClick={goHome} title="Back to your projects"><FolderOpen size={15} /><span>{project.name}</span><ChevronDown size={13} /></button> : <span className="top-caption">Training Studio 3.0</span>}
      <div className="top-fill" />
      <button className="command-button" onClick={() => { setQuery(''); setDialog('palette'); }} aria-label="Search commands"><Command size={14} /><span>Search commands</span><kbd>Ctrl K</kbd></button>
      <button className="icon-button" aria-label="Help and keyboard shortcuts" onClick={() => setDialog('help')}><CircleHelp size={18} /></button>
      <button className="icon-button" aria-label="Settings" onClick={() => setDialog('settings')}><Settings2 size={18} /></button>
    </header>
    {(error || ws.saveError) && <div className="alert" role="alert"><span>{ws.saveError || error}</span>{ws.saveError && <button className="button small" onClick={ws.conflicted ? () => location.reload() : ws.retry}>{ws.conflicted ? 'Reload saved project' : 'Retry save'}</button>}{error && <button className="icon-button" aria-label="Dismiss error" onClick={() => setError('')}><X size={16} /></button>}</div>}

    {importStatus && <p className="alert" role="status">{importStatus}</p>}
    {project ? <>
      <nav aria-label="Editor modes" className="modebar">
        <button className="icon-button sidebar-toggle" aria-label={sidebar ? 'Hide project outliner' : 'Show project outliner'} onClick={() => setSidebar(value => !value)}>{sidebar ? <PanelLeftClose size={17} /> : <Menu size={17} />}</button>
        {modes.map(item => {
          const Icon = modeIcons[item];
          return <button key={item} className={mode === item ? 'mode active' : 'mode'} aria-current={mode === item ? 'page' : undefined} onClick={() => show(item)}><Icon size={16} />{modeLabels[item]}</button>;
        })}
        <div className="top-fill" />
        <button className="icon-button" title="Undo" aria-label="Undo" disabled={!ws.canUndo} onClick={ws.undo}><Undo2 size={17} /></button>
        <button className="icon-button" title="Redo" aria-label="Redo" disabled={!ws.canRedo} onClick={ws.redo}><Redo2 size={17} /></button>
      </nav>
      <div className={sidebar ? 'editor with-sidebar' : 'editor'}>
        {sidebar && <aside className="outliner">
          <div className="section-label">Project outliner</div>
          <button className="outliner-project" onClick={goHome}><Box size={16} /> <span>{project.name}</span><ChevronRight size={14} /></button>
          <div className="outliner-line" />
          <button className={mode === 'data' ? 'outliner-row selected' : 'outliner-row'} onClick={() => show('data')}><Database size={15} /><span>Dataset</span><small>{project.samples.length}</small></button>
          <button className={mode === 'design' ? 'outliner-row selected' : 'outliner-row'} onClick={() => show('design')}><Layers3 size={15} /><span>Model</span><small>{project.model.layers.length}</small></button>
          <button className={mode === 'train' ? 'outliner-row selected' : 'outliner-row'} onClick={() => show('train')}><Activity size={15} /><span>Runs</span><small>{training.context?.projectId === project.id ? 'Active' : project.runs.length}</small></button>
          <div className="outliner-bottom"><span className="status-dot" /> Local workspace</div>
        </aside>}
        <main id="main" className="editor-main">
          <div className="page-title"><div><p className="breadcrumbs">Workspace <ChevronRight size={13} /> {project.name}</p><h1>{modeLabels[mode]}</h1><p>{taskNames[project.task]}</p></div></div>
          {project.guided && <Guide project={project} show={show} dismiss={() => update(value => ({ ...value, guided: false }), false)} />}
          <Suspense fallback={<p role="status">Opening {modeLabels[mode]}…</p>}>
            {mode === 'design' ? <ModelBuilder key={project.id} project={project} update={update} navigate={show} /> :
              mode === 'data' ? <DataStudio key={project.id} project={project} update={update} log={log} next={() => show('design')} /> :
              mode === 'train' ? <TrainStudio key={project.id} project={project} update={update} log={log} training={training} next={() => show('evaluate')} data={() => show('data')} /> :
              mode === 'evaluate' ? <EvaluateStudio key={project.id} project={project} update={update} log={log} next={() => show('play')} train={() => show('train')} /> :
              mode === 'play' ? <PlayStudio key={project.id} project={project} update={update} log={log} next={() => show('ship')} train={() => show('train')} /> :
              <ShipStudio key={project.id} project={project} update={update} log={log} train={() => show('train')} />}
          </Suspense>
        </main>
      </div>
    </> : <main id="main" className="home">
      <section className="hero">
        <div className="hero-content">
          <p className="eyebrow"><span className="status-dot" /> YOUR LOCAL AI WORKSPACE</p>
          <h1>Build a model.<br /><em>Make it yours.</em></h1>
          <p>Train, test and ship small AI models in your browser. Your data stays on this device.</p>
          <div className="row-actions">
            <button className="button primary" onClick={() => setDialog('create')} disabled={isBusy}><Plus size={18} /> New project <ArrowRight size={17} /></button>
            <button className="button" onClick={() => setDialog('vision')}><ScanLine size={18} /> Vision Trainer</button>
            <button className="button" onClick={() => setDialog('games')}><Gamepad2 size={18} /> Game Lab</button>
            <button className="button" disabled={isBusy || Boolean(importStatus || building)} onClick={() => importInput.current?.click()}><FileUp size={16} /> Import project</button>
            <button className="button" disabled={isBusy || Boolean(importStatus || building)} onClick={() => setDialog('hub')}>Import from Hugging Face</button>
            <button className="button" disabled={isBusy || Boolean(importStatus || building)} onClick={() => setDialog('github-import')}>Import a GitHub experiment</button>
          </div>
        </div>
        <div className="hero-graphic" aria-hidden="true">
          <div className="hero-grid" />
          <div className="hero-network">
            <div className="network-orbit orbit-one" /><div className="network-orbit orbit-two" /><div className="network-orbit orbit-three" />
            <span className="network-node net-data"><Database size={22} /><span>Data</span></span>
            <span className="network-node net-core"><Layers3 size={40} /></span>
            <span className="network-node net-play"><Play size={22} /><span>Play</span></span>
            <span className="net-light net-light-one" /><span className="net-light net-light-two" /><span className="net-light net-light-three" />
          </div>
        </div>
      </section>
      <section className="home-section" aria-label="Guided templates">
        <div className="section-title"><div><h2>Start from a template</h2><p>Train your first model with sample data.</p></div><div className="row-actions"><button className="button small" onClick={() => setDialog('reinforcement')}>Grid-world lab</button><button className="button small" onClick={() => setDialog('extensions')}>Browse extensions</button></div></div>
        <div className="template-grid">{templates.map(template => {
          const Icon = templateIcons[template.id];
          return <button className={`template-card ${template.color}`} key={template.id} disabled={isBusy || Boolean(building)} onClick={() => { void openTemplate(template); }}>
            <span className="template-top"><span className="tile-icon"><Icon size={19} /></span><ArrowRight size={16} /></span>
            <strong>{template.name}</strong><small>{building === template.id ? 'Preparing examples…' : template.description}</small>
          </button>;
        })}</div>
      </section>
      <section className="home-section" aria-label="Projects">
        <div className="section-title"><div><h2>{showArchive ? 'Archived projects' : 'Your projects'}</h2><p>Saved locally on this device.</p></div><button className="button small" onClick={() => setShowArchive(value => !value)}>{showArchive ? 'Recent projects' : 'Archive'}</button></div>
        {isBusy ? <p role="status">Opening workspace…</p> : recent.length ? <div className="project-list">
          {recent.map(item => <div className="project-row" key={item.id}>
            <button className="project-open" disabled={item.archived} onClick={() => open(item.id)}><span className="project-icon"><Box size={19} /></span><span><strong>{item.name}</strong><small>{taskNames[item.task]} · {item.samples.length} examples</small></span></button>
            <div className="row-actions">
              <button className="button small" onClick={() => { void ws.duplicate(item).catch(cause => log(errorMessage(cause), 'error')); }}>Duplicate</button>
              <button className="button small" onClick={() => ws.update(item.id, value => ({ ...value, archived: !value.archived }))}>{item.archived ? 'Restore' : 'Archive'}</button>
              <button className="button small danger" onClick={() => setRemove(item)}>Delete</button>
            </div>
          </div>)}
        </div> : <Empty icon={<FolderOpen size={25} />} title={showArchive ? 'No archived projects' : 'No projects yet'} description={showArchive ? 'Projects you archive will appear here.' : 'Create a project to start building your first model.'} />}
      </section>
      <nav className="home-links" aria-label="Forge tools and resources">
        {marketplaceEnabled && <button className="text-button" onClick={() => setDialog('marketplace')}>Template marketplace</button>}
        {teamsEnabled && <button className="text-button" onClick={() => setDialog('team')}>Team workspaces</button>}
        <button className="text-button" onClick={() => setDialog('classroom')}>Classroom</button>
        <button className="text-button" onClick={() => setDialog('inspect-file')}>Inspect model file</button>
        <button className="text-button" onClick={() => setDialog('lora')}>LoRA fine-tuning</button>
        <button className="text-button" onClick={() => setDialog('lessons')}>Guided lessons</button>
        <button className="text-button" onClick={() => setDialog('guide')}>Guide</button>
        <button className="text-button" onClick={() => setDialog('glossary')}>Glossary</button>
        <button className="text-button" onClick={() => setDialog('privacy')}>Privacy</button>
        <button className="text-button" onClick={() => setDialog('terms')}>Terms</button>
        <a href="https://github.com/hassanraza-ai/gui-ai-trainer/issues">Feedback</a>
      </nav>
    </main>}

    {project && consoleOpen && <section className="console-panel" aria-label="Console">
      <div className="section-title">
        <h2 className="section-label">Activity log</h2>
        <select className="compact-select" aria-label="Log level" value={logLevel} onChange={event => setLogLevel(event.target.value)}>
          <option value="all">All levels</option><option value="info">Information</option><option value="success">Success</option><option value="error">Errors</option>
        </select>
      </div>
      {visibleLogs.length ? visibleLogs.map((entry, index) => <div key={index} className={`log-line ${entry.level}`}>
        <time>{entry.at}</time><span>{entry.message}</span>
      </div>) : <p className="muted">{logs.length ? 'No entries match this level.' : 'Project events will appear here.'}</p>}
    </section>}
    <footer className="statusbar">
      <div><HardDrive size={14} /> <span>On this device</span></div>
      {project && <div role="status" aria-live="polite"><span className={`status-dot ${ws.saveState}`} />{ws.saveState === 'saving' ? 'Saving…' : ws.saveState === 'error' ? 'Save failed' : 'Saved'}</div>}
      <div className="top-fill" />
      {training.context && <button className="text-button" onClick={() => { ws.select(training.context!.projectId); show('train'); }}><Activity size={14} /> {training.context.status === 'paused' ? 'Training paused' : 'Training active'}</button>}
      {project && <button className="text-button" aria-expanded={consoleOpen} onClick={() => setConsoleOpen(value => !value)}><Terminal size={14} /> Console</button>}
      <button className="text-button" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label="Toggle appearance">{theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}</button>
    </footer>

    {assignment && <Modal title="Open classroom assignment" close={() => {
      if (importStatus) return;
      history.replaceState(history.state, '', location.pathname + location.search);
      setAssignment('');
    }}><div className="form-stack">
      <p>Open a local project with the sample dataset and the assignment seed.</p>
      <button className="button primary" disabled={!!importStatus} onClick={() => {
        setImportStatus('Opening classroom assignment…');
        void import('./data/classroom').then(({ projectFromAssignment }) => projectFromAssignment(assignment))
          .then(opened => ws.add(opened)).then(() => {
            history.replaceState(history.state, '', location.pathname + location.search);
            setAssignment('');
            show('design');
          }).catch(error => log(errorMessage(error), 'error')).finally(() => setImportStatus(''));
      }}>Open assignment</button>
    </div></Modal>}
    {recipe && <Modal title="Open shared recipe" close={dismissRecipe}><div className="form-stack">
      <p className="muted">Create a local project from the architecture and training settings in this link.</p>
      <button className="button primary" onClick={() => {
        const code = recipe; dismissRecipe();
        void import('./data/bundle').then(({ projectFromRecipe }) => ws.add(projectFromRecipe(code))).then(() => show('design')).catch(error => log(errorMessage(error), 'error'));
      }}>Open recipe</button>
    </div></Modal>}
    {dialog === 'create' && <CreateDialog close={close} create={async item => { await ws.add(item); show('design'); log(`Created ${item.name}`, 'success'); }} />}
    {dialog === 'settings' && <Modal title="Workspace settings" close={close}><div className="form-stack"><label>Appearance<select value={theme} onChange={event => setTheme(event.target.value as Theme)}><option value="dark">Dark</option><option value="light">Light</option><option value="contrast">High contrast</option></select></label><p className="muted">Projects, datasets, and trained models are stored in this browser profile.</p>
      {createElement('privacy-settings')}
      <StorageSettings canClear={!training.context && !building && !importStatus} canExport={!training.context && !building && !importStatus && ws.saveState === 'saved'}
        clear={() => { close(); setClearData(true); }} log={log} />
    </div></Modal>}
    {clearData && <Modal title="Clear local workspace?" close={() => { if (!resetting) setClearData(false); }}>
      <p className="muted">This deletes all Forge projects, examples, saved tests, and checkpoints in this browser profile. Download backups before continuing.</p>
      <div className="modal-actions"><button className="button" disabled={resetting} onClick={() => setClearData(false)}>Keep workspace</button>
        <button className="button danger" disabled={resetting || Boolean(training.context)} onClick={() => {
          setResetting(true);
          void ws.reset().then(() => { setClearData(false); log('Local workspace cleared.', 'success'); })
            .catch(error => log(errorMessage(error), 'error')).finally(() => setResetting(false));
        }}>{resetting ? 'Clearing…' : 'Clear local workspace'}</button></div>
    </Modal>}
    {dialog === 'help' && <Modal title="Keyboard shortcuts" close={close}><dl className="shortcuts"><div><dt>Search commands</dt><dd><kbd>Ctrl / ⌘ K</kbd></dd></div><div><dt>Undo or redo edits</dt><dd><kbd>Ctrl / ⌘ Z</kbd> <kbd>Shift</kbd></dd></div><div><dt>Switch editor modes</dt><dd><kbd>1 – 6</kbd></dd></div><div><dt>Start training</dt><dd><kbd>R</kbd></dd></div><div><dt>Pause or resume training</dt><dd><kbd>Space</kbd></dd></div><div><dt>Show shortcuts</dt><dd><kbd>?</kbd></dd></div></dl></Modal>}
    {(dialog === 'guide' || dialog === 'glossary' || dialog === 'privacy' || dialog === 'terms') && <Modal title={helpPages[dialog].title} close={close}>
      <p className="muted">{helpPages[dialog].description}</p>
      {dialog === 'privacy' && createElement('privacy-settings')}
      <div className="flow-stack top-gap">{helpPages[dialog].sections.map(([heading, body]) => <section className="help-section" key={heading}><h3>{heading}</h3><p>{body}</p></section>)}</div>
    </Modal>}
    {dialog === 'lessons' && <Suspense fallback={<p role="status">Opening guided lessons…</p>}>
      <Lessons close={close} open={template => { close(); void openTemplate(template); }} />
    </Suspense>}
    {dialog === 'classroom' && <Suspense fallback={<p role="status">Opening Classroom…</p>}>
      <Classroom close={close} />
    </Suspense>}
    {dialog === 'marketplace' && <Suspense fallback={<p role="status">Opening the template marketplace…</p>}>
      <Marketplace close={close} />
    </Suspense>}
    {dialog === 'team' && <Suspense fallback={<p role="status">Opening team workspaces…</p>}>
      <TeamWorkspaces project={project} update={update} review={teamReview} close={() => { setTeamReview(undefined); close(); }} open={async imported => {
        await ws.add(imported);
        close();
        show('design');
      }} />
    </Suspense>}
    {dialog === 'inspect-file' && <Suspense fallback={<p role="status">Opening inspector…</p>}><FileInspector close={close} /></Suspense>}
    {dialog === 'lora' && <Suspense fallback={<p role="status">Opening LoRA fine-tuning…</p>}>
      <LoraLab close={close} />
    </Suspense>}
    {dialog === 'vision' && <Suspense fallback={<p role="status">Opening Vision Trainer…</p>}>
      <Vision games={()=>{history.replaceState(history.state,'','#games');setDialog('games');}} close={()=>{
        if(location.hash==='#vision')history.replaceState(history.state,'',location.pathname+location.search);
        close();
      }}/>
    </Suspense>}
    {dialog === 'games' && <Suspense fallback={<p role="status">Opening Game Lab…</p>}>
      <GameLab vision={()=>{history.replaceState(history.state,'','#vision');setDialog('vision');}} close={() => {
        if (location.hash === '#games') history.replaceState(history.state, '', location.pathname + location.search);
        close();
      }} />
    </Suspense>}
    {dialog === 'reinforcement' && <Suspense fallback={<p role="status">Opening grid-world lab…</p>}>
      <ReinforcementLab close={close} />
    </Suspense>}
    {dialog === 'extensions' && <Suspense fallback={<p role="status">Opening extensions…</p>}>
      <ExtensionCatalog close={close} create={async project => {
        await ws.add(project);
        close();
        show('design');
      }} />
    </Suspense>}
    {dialog === 'github-import' && <Suspense fallback={<p role="status">Opening GitHub import…</p>}>
      <GitHubDialog close={close} onImport={async imported => {
        await ws.add(imported);
        close();
        show('design');
        log(`Imported ${imported.name} from GitHub.`, 'success');
      }} />
    </Suspense>}
    {dialog === 'hub' && <Suspense fallback={<p role="status">Opening Hugging Face import…</p>}>
      <HubDialog mode="restore" close={close} onRestore={async imported => {
        await ws.add(imported);
        close();
        show('play');
        log(`Imported ${imported.name} from Hugging Face.`, 'success');
      }} />
    </Suspense>}
    {dialog === 'palette' && <Modal title="Search commands" close={close}><form className="form-stack" onSubmit={event => { event.preventDefault(); commands[0]?.action(); }}><input autoFocus placeholder="Find an action…" aria-label="Find an action" value={query} onChange={event => setQuery(event.target.value)} /><div className="commands">{commands.map(item => { const Icon = item.icon; return <button key={item.name} type="button" onClick={item.action}><Icon size={17} />{item.name}<ChevronRight size={15} /></button>; })}{!commands.length && <p className="muted">No matching actions.</p>}</div></form></Modal>}
    {remove && <Modal title="Delete project?" close={() => setRemove(undefined)}><p className="muted">{remove.name} and its model checkpoints will be deleted from this browser.</p><div className="modal-actions"><button className="button" onClick={() => setRemove(undefined)}><ArrowLeft size={15} /> Keep project</button><button className="button danger" onClick={() => { const item = remove; setRemove(undefined); if (training.context?.projectId === item.id) { log('Stop the active run before deleting its project.', 'error'); return; } void ws.remove(item).catch(cause => log(errorMessage(cause), 'error')); }}>Delete project</button></div></Modal>}
    <div className="sr-only" role="status">{logs.at(-1)?.message}</div>
  </div>;
}

export function PageTitle({ title, description, children }: { title: string; description?: string; children?: ReactNode }) {
  return <div className="page-title"><div><h1>{title}</h1>{description && <p>{description}</p>}</div>{children && <div className="row-actions">{children}</div>}</div>;
}

export const checkIcon = <Check size={16} />;
