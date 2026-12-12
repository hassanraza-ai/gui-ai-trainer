import { useEffect, useState } from 'react';
import { Activity, ArrowDownToLine, ChartNoAxesCombined, Database, Filter, Layers3, ScanLine, SlidersHorizontal, Split, Target } from 'lucide-react';
import { Background, Controls, Handle, MarkerType, MiniMap, Position, ReactFlow, useNodesState, type Edge, type Node, type NodeProps } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { defaultGraph, graphNodes, type GraphNode, type Project } from '../domain';
import { connectionError, graphError, graphPorts, projectModelInfo } from '../ml/spec';
import type { UpdateProject } from '../App';

const nodeIcons = {
  dataset: Database, transform: Filter, split: Split, model: Layers3, loss: Target, optimizer: SlidersHorizontal,
  trainer: Activity, evaluator: ChartNoAxesCombined, playground: ScanLine, exporter: ArrowDownToLine,
};
type PipelineNode = Node<{ station: GraphNode; summary: string; invalid: boolean }, 'station'>;
const portColors: Record<string, string> = {
  Dataset: 'var(--blue)', Splits: 'var(--green)', Model: 'var(--accent)', Optimizer: 'var(--purple)',
  Loss: 'var(--red)', Run: 'var(--accent)', Metrics: 'var(--green)', Prediction: 'var(--blue)', Artifact: 'var(--purple)',
};

function Station({ data, selected }: NodeProps<PipelineNode>) {
  const ports = graphPorts[data.station];
  const Icon = nodeIcons[data.station];
  return <div className={`graph-node ${selected ? 'selected' : ''}`}>
    {ports.input.map((name, index) => <Handle key={name} id={name} type="target" position={Position.Left} style={{ top: 22 + index * 12, background: portColors[name] }} title={name} />)}
    <div><span className="tile-icon"><Icon size={16} /></span><strong>{ports.label}</strong>{data.invalid && <span className="negative" aria-label="Has an error">!</span>}</div>
    <small>{data.summary}</small>
    <Handle id={ports.output} type="source" position={Position.Right} style={{ background: portColors[ports.output] }} title={ports.output} />
  </div>;
}
const nodeTypes = { station: Station };

function nodesFor(project: Project): PipelineNode[] {
  const summaries: Record<GraphNode, string> = {
    dataset: `${project.samples.length} examples`, transform: project.graph.tableTransform || project.graph.tableExtension ? 'JavaScript table transform' : Object.values(project.augment).some(Boolean) ? 'Augment training inputs' : 'Resize and normalize',
    split: 'Train / validation / test', model: project.model.name, loss: project.config.loss === 'mae' ? 'MAE' : 'Task default',
    optimizer: project.config.optimizer.toUpperCase(), trainer: `${project.config.epochs} epochs`, evaluator: 'Compare predictions',
    playground: 'Live model input', exporter: 'Portable model files',
  };
  const trainerError = Boolean(graphError(project.graph));
  const modelError = Boolean(projectModelInfo(project).error);
  return graphNodes.map(id => ({
    id, position: project.graph.positions[id] ?? defaultGraph.positions[id]!,
    type: 'station', data: { station: id, summary: summaries[id], invalid: id === 'trainer' && trainerError || id === 'model' && modelError },
    ariaLabel: `${graphPorts[id].label} node`, deletable: false,
  }));
}

export default function Pipeline({ project, update }: { project: Project; update: UpdateProject }) {
  const [nodes, setNodes, onNodesChange] = useNodesState(nodesFor(project));
  const [notice, setNotice] = useState('');
  const [selected, setSelected] = useState<GraphNode>('model');
  const [incoming, setIncoming] = useState<GraphNode>('dataset');
  useEffect(() => {
    setNodes(current => nodesFor(project).map(node => ({ ...node, selected: current.find(item => item.id === node.id)?.selected })));
  }, [project]);

  const edges: Edge[] = project.graph.edges.map(({ source, target }) => ({
    id: `${source}-${target}`, source, target, sourceHandle: graphPorts[source].output, targetHandle: graphPorts[source].output,
    style: { stroke: portColors[graphPorts[source].output], strokeWidth: 1.5 },
    markerEnd: { type: MarkerType.ArrowClosed, color: portColors[graphPorts[source].output] },
  }));

  function connect(source: GraphNode, target: GraphNode, handle?: string | null) {
    const message = connectionError(project.graph, source, target);
    if (message || (handle && handle !== graphPorts[source].output)) {
      setNotice(message ?? `Use the ${graphPorts[source].output} port for this connection.`);
      return;
    }
    setNotice('');
    update(value => ({ ...value, graph: { ...value.graph, edges: [...value.graph.edges, { source, target }] } }));
  }

  return <div className="flow-stack">
    <div className="pipeline-canvas" aria-label="Pipeline graph">
      <ReactFlow
        aria-label="Pipeline graph" nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView minZoom={0.2} maxZoom={2}
        onNodesChange={onNodesChange}
        onNodeDragStop={(_event, _node, moved) => update(value => ({ ...value, graph: {
          ...value.graph, positions: { ...value.graph.positions, ...Object.fromEntries(moved.map(item => [item.id, item.position])) },
        } }))}
        onNodeClick={(_event, node) => setSelected(node.id as GraphNode)}
        onEdgesDelete={deleted => update(value => ({ ...value, graph: { ...value.graph, edges: value.graph.edges.filter(edge => !deleted.some(item => item.source === edge.source && item.target === edge.target)) } }))}
        onConnect={params => connect(params.source as GraphNode, params.target as GraphNode, params.targetHandle)}
        onConnectEnd={(_event, state) => {
          if (!state.isValid && state.fromNode) setNotice('Connect an output to an input with the same type.');
        }}
        >
        <Background gap={18} size={1} color="var(--line-strong)" />
        <Controls showInteractive={false} />
        <MiniMap className="pipeline-minimap" pannable zoomable nodeColor="var(--accent)" maskColor="var(--surface)" />
      </ReactFlow>
    </div>
    <div className="panel padding form-stack">
      <div className="section-title"><div><h3>Node connections</h3><p>Edit connections with the graph or the controls below.</p></div><button className="button small" onClick={() => { setNotice(''); update(value => ({ ...value, graph: structuredClone(defaultGraph) })); }}>Reset pipeline</button></div>
      <div className="field-grid">
        <label className="field">From<select value={incoming} onChange={event => setIncoming(event.target.value as GraphNode)}>{graphNodes.map(node => <option key={node} value={node}>{graphPorts[node].label} · {graphPorts[node].output}</option>)}</select></label>
        <label className="field">To<select value={selected} onChange={event => setSelected(event.target.value as GraphNode)}>{graphNodes.map(node => <option key={node} value={node}>{graphPorts[node].label}</option>)}</select></label>
        <button className="button" onClick={() => connect(incoming, selected)}>Connect nodes</button>
      </div>
      {(notice || graphError(project.graph)) && <p className="negative" role="status">{notice || graphError(project.graph)}</p>}
      {project.graph.edges.filter(edge => edge.target === selected).map(edge => <div className="balance-row" key={edge.source}><small>{graphPorts[edge.source].label} → {graphPorts[edge.target].label}</small><button className="button small danger" onClick={() => update(value => ({ ...value, graph: { ...value.graph, edges: value.graph.edges.filter(item => item.source !== edge.source || item.target !== edge.target) } }))}>Remove connection</button></div>)}
    </div>
  </div>;
}
