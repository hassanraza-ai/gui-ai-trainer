import { lazy, Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import {
  Activity, ArrowDownToLine, ArrowLeft, ArrowRight, Box, ChartNoAxesCombined, Check, ChevronDown, ChevronRight,
  CircleHelp, Command, Database, FolderOpen, HardDrive, House, Layers3, Menu, Moon, PanelLeftClose,
  Play, Plus, Redo2, Shapes, Grid2X2, Tags, Flower2, Zap, ScanLine, Settings2, Sun, Terminal, Undo2, X,
} from 'lucide-react';
import { createProject, errorMessage, modeLabels, taskNames, type Mode, type Project, type Task } from './domain';
import { useWorkspace } from './data/workspace';
import { projectFromTemplate, templates, type Template } from './data/templates';

const DataStudio = lazy(() => import('./components/DataStudio'));
const templateIcons = { shapes: Shapes, textures: Grid2X2, badges: Tags, flowers: Flower2, energy: Zap };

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
    element.querySelector('input:not([type=hidden])')?.scrollIntoView({ block: 'nearest' });
    element.querySelector<HTMLElement>('input:not([type=hidden])')?.focus();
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

export function App() {
  const ws = useWorkspace();
  const project = ws.active;
  const [mode, setMode] = useState<Mode>('design');
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = localStorage.getItem('forge-theme');
    return saved === 'light' || saved === 'contrast' ? saved : 'dark';
  });
  const [dialog, setDialog] = useState<'create' | 'settings' | 'help' | 'palette' | null>(null);
  const [query, setQuery] = useState('');
  const [sidebar, setSidebar] = useState(true);
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [showArchive, setShowArchive] = useState(false);
  const [logs, setLogs] = useState<{ message: string; level: string; at: string }[]>([]);
  const [error, setError] = useState('');
  const [remove, setRemove] = useState<Project>();
  const [building, setBuilding] = useState<string>();
  const starting = useRef(false);

  const log: Log = (message, level = 'info') => {
    setLogs(previous => [...previous.slice(-149), { message, level, at: new Date().toLocaleTimeString() }]);
    if (level === 'error') setError(message);
  };
  const update: UpdateProject = (apply, history) => {
    if (project) ws.update(project.id, apply, history);
  };
  const show = (next: Mode) => { setMode(next); };
  const open = (id: string) => { ws.select(id); show('design'); };
  const goHome = () => ws.select(null);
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
      if (project && /^[1-6]$/.test(event.key)) show(modes[Number(event.key) - 1]);
    };
    window.addEventListener('keydown', handle);
    return () => window.removeEventListener('keydown', handle);
  });

  const commands = [
    { name: 'New project', icon: Plus, action: () => setDialog('create') },
    { name: 'Workspace home', icon: House, action: () => { close(); goHome(); } },
    { name: 'Settings', icon: Settings2, action: () => setDialog('settings') },
    { name: 'Keyboard shortcuts', icon: CircleHelp, action: () => setDialog('help') },
    ...project ? modes.map(item => ({ name: `Go to ${modeLabels[item]}`, icon: modeIcons[item], action: () => { close(); show(item); } })) : [],
  ].filter(command => command.name.toLowerCase().includes(query.toLowerCase()));

  const recent = useMemo(() => ws.projects.filter(item => Boolean(item.archived) === showArchive), [ws.projects, showArchive]);
  const isBusy = ws.saveState === 'loading';

  return <div className="app-shell">
    <a href="#main" className="skip-link">Skip to content</a>
    <header className="topbar">
      <button className="wordmark" onClick={goHome} aria-label="Forge workspace"><span className="brand-icon"><img src={`${import.meta.env.BASE_URL}forge.svg`} alt="" /></span><strong>forge<span>.</span></strong></button>
      <div className="top-separator" />
      {project ? <button className="project-switch" onClick={goHome} title="Back to your projects"><FolderOpen size={15} /><span>{project.name}</span><ChevronDown size={13} /></button> : <span className="top-caption">Training Studio</span>}
      <div className="top-fill" />
      <button className="command-button" onClick={() => { setQuery(''); setDialog('palette'); }} aria-label="Search commands"><Command size={14} /><span>Search commands</span><kbd>Ctrl K</kbd></button>
      <button className="icon-button" aria-label="Help and keyboard shortcuts" onClick={() => setDialog('help')}><CircleHelp size={18} /></button>
      <button className="icon-button" aria-label="Settings" onClick={() => setDialog('settings')}><Settings2 size={18} /></button>
    </header>
    {(error || ws.saveError) && <div className="alert" role="alert"><span>{ws.saveError || error}</span>{ws.saveError && <button className="button small" onClick={ws.retry}>Retry save</button>}{error && <button className="icon-button" aria-label="Dismiss error" onClick={() => setError('')}><X size={16} /></button>}</div>}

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
          <button className={mode === 'train' ? 'outliner-row selected' : 'outliner-row'} onClick={() => show('train')}><Activity size={15} /><span>Runs</span><small>{project.runs.length}</small></button>
          <div className="outliner-bottom"><span className="status-dot" /> Local workspace</div>
        </aside>}
        <main id="main" className="editor-main">
          <div className="page-title"><div><p className="breadcrumbs">Workspace <ChevronRight size={13} /> {project.name}</p><h1>{modeLabels[mode]}</h1><p>{taskNames[project.task]}</p></div></div>
          {mode === 'design' ? <div className="panel padding form-stack project-details">
            <h2>Project details</h2>
            <label>Project name<input value={project.name} maxLength={80} onChange={event => {
              const name = event.target.value;
              if (name.trim()) update(value => ({ ...value, name }));
            }} /></label>
            <label>Description<textarea value={project.description} rows={3} maxLength={500} onChange={event => update(value => ({ ...value, description: event.target.value }))} /></label>
            <button className="button primary" onClick={() => show('data')}>Open dataset <ArrowRight size={16} /></button>
          </div> : mode === 'data' ? <Suspense fallback={<p role="status">Opening dataset…</p>}><DataStudio key={project.id} project={project} update={update} log={log} next={() => show('design')} /></Suspense> : <Empty icon={<Layers3 size={24} />} title={modeLabels[mode]} description="Use the workspace tabs to move through your project." />}
        </main>
      </div>
    </> : <main id="main" className="home">
      <section className="hero">
        <div className="hero-content">
          <p className="eyebrow"><span className="status-dot" /> YOUR LOCAL AI WORKSPACE</p>
          <h1>Build a model.<br /><em>Make it yours.</em></h1>
          <p>Train, test and ship small AI models in your browser. Your data stays on this device.</p>
          <button className="button primary" onClick={() => setDialog('create')} disabled={isBusy}><Plus size={18} /> New project <ArrowRight size={17} /></button>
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
        <div className="section-title"><div><h2>Start from a template</h2><p>Train your first model with sample data.</p></div></div>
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
    </main>}

    {project && consoleOpen && <section className="console-panel" aria-label="Console">
      <div className="section-label">Activity log</div>
      {logs.length ? logs.map((entry, index) => <div key={index} className={`log-line ${entry.level}`}><time>{entry.at}</time>{entry.message}</div>) : <p className="muted">Project events will appear here.</p>}
    </section>}
    <footer className="statusbar">
      <div><HardDrive size={14} /> <span>On this device</span></div>
      {project && <div role="status" aria-live="polite"><span className={`status-dot ${ws.saveState}`} />{ws.saveState === 'saving' ? 'Saving…' : ws.saveState === 'error' ? 'Save failed' : 'Saved'}</div>}
      <div className="top-fill" />
      {project && <button className="text-button" aria-expanded={consoleOpen} onClick={() => setConsoleOpen(value => !value)}><Terminal size={14} /> Console</button>}
      <button className="text-button" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label="Toggle appearance">{theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}</button>
    </footer>

    {dialog === 'create' && <CreateDialog close={close} create={async item => { await ws.add(item); show('design'); log(`Created ${item.name}`, 'success'); }} />}
    {dialog === 'settings' && <Modal title="Workspace settings" close={close}><div className="form-stack"><label>Appearance<select value={theme} onChange={event => setTheme(event.target.value as Theme)}><option value="dark">Dark</option><option value="light">Light</option><option value="contrast">High contrast</option></select></label><p className="muted">Projects, datasets, and trained models are stored in this browser profile.</p></div></Modal>}
    {dialog === 'help' && <Modal title="Keyboard shortcuts" close={close}><dl className="shortcuts"><div><dt>Search commands</dt><dd><kbd>Ctrl / ⌘ K</kbd></dd></div><div><dt>Undo or redo edits</dt><dd><kbd>Ctrl / ⌘ Z</kbd> <kbd>Shift</kbd></dd></div><div><dt>Switch editor modes</dt><dd><kbd>1 – 6</kbd></dd></div><div><dt>Show shortcuts</dt><dd><kbd>?</kbd></dd></div></dl></Modal>}
    {dialog === 'palette' && <Modal title="Search commands" close={close}><form className="form-stack" onSubmit={event => { event.preventDefault(); commands[0]?.action(); }}><input autoFocus placeholder="Find an action…" aria-label="Find an action" value={query} onChange={event => setQuery(event.target.value)} /><div className="commands">{commands.map(item => { const Icon = item.icon; return <button key={item.name} type="button" onClick={item.action}><Icon size={17} />{item.name}<ChevronRight size={15} /></button>; })}{!commands.length && <p className="muted">No matching actions.</p>}</div></form></Modal>}
    {remove && <Modal title="Delete project?" close={() => setRemove(undefined)}><p className="muted">{remove.name} and its model checkpoints will be deleted from this browser.</p><div className="modal-actions"><button className="button" onClick={() => setRemove(undefined)}><ArrowLeft size={15} /> Keep project</button><button className="button danger" onClick={() => { const item = remove; setRemove(undefined); void ws.remove(item).catch(cause => log(errorMessage(cause), 'error')); }}>Delete project</button></div></Modal>}
    <div className="sr-only" role="status">{logs.at(-1)?.message}</div>
  </div>;
}

export function PageTitle({ title, description, children }: { title: string; description?: string; children?: ReactNode }) {
  return <div className="page-title"><div><h1>{title}</h1>{description && <p>{description}</p>}</div>{children && <div className="row-actions">{children}</div>}</div>;
}

export const checkIcon = <Check size={16} />;
