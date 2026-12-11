import { seeded } from '../data/dataset';
import { isImage, type Layer, type Project, type Run, type SearchTrial } from '../domain';
import { usesAugmentation } from './spec';

function resized(layer: Layer, width: number) {
  if (layer.disabled) return layer;
  if (layer.type === 'dense') return { ...layer, units: Math.min(1024, Math.max(1, Math.round(layer.units * width))) };
  if (layer.type === 'conv') return { ...layer, filters: Math.min(256, Math.max(1, Math.round(layer.filters * width))) };
  return layer;
}

export function searchCandidates(project: Project, id: string, total: number) {
  const random = seeded(project.config.seed);
  const scaleWidth = !project.model.layers.some(layer => layer.type === 'reshape' && !layer.disabled);
  const useAugment = isImage(project.task) && usesAugmentation(project.graph) &&
    Object.values(project.augment).some(value => typeof value === 'number' && value > 0);
  const source = project.model.layers;
  const existingDropout = source.some(layer => layer.type === 'dropout' && !layer.disabled);
  return Array.from({ length: total }, (_, offset) => {
    const width = offset && scaleWidth ? [0.75, 1, 1.25][Math.floor(random() * 3)] : 1;
    const dropout = offset && (existingDropout || source.length < 32) ? Math.round(random() * 40) / 100 : null;
    const augmentation = offset && useAugment ? [0.5, 1, 1.5][Math.floor(random() * 3)] : null;
    const trial: SearchTrial = { id, index: offset + 1, total, width, dropout, augmentation };
    const learningRate = offset ? Math.min(1, Math.max(0.000001, project.config.learningRate * 10 ** (2 * random() - 1))) : project.config.learningRate;
    const layers = source.map(layer => dropout !== null && layer.type === 'dropout' && !layer.disabled ? { ...layer, rate: dropout } : resized(layer, width));
    if (dropout !== null && dropout > 0 && !existingDropout) layers.push({ id: `search-${id}`, type: 'dropout', rate: dropout });
    const augment = augmentation === null ? project.augment : {
      ...project.augment,
      rotate: Math.min(45, project.augment.rotate * augmentation), crop: Math.min(0.7, project.augment.crop * augmentation),
      jitter: Math.min(0.6, project.augment.jitter * augmentation), blur: Math.min(3, project.augment.blur * augmentation),
    };
    return { trial, project: { ...project, model: { ...project.model, layers }, config: { ...project.config, learningRate }, augment } };
  });
}

export function trialLoss(run: Run) {
  if (!run.checkpoint || (run.status !== 'completed' && run.status !== 'stopped')) return null;
  const loss = run.metrics.find(metric => metric.epoch === (run.bestEpoch ?? run.checkpoint))?.valLoss;
  return typeof loss === 'number' && Number.isFinite(loss) ? loss : null;
}
