import { isRegression, type Prediction, type Run, type Split } from '../domain';

const divide = (numerator: number, denominator: number) => denominator ? numerator / denominator : 0;
const logProbability = (value: number) => Math.log(Math.max(1e-7, Math.min(1, value)));
export const rank = (values: number[]) => values.map((value, index) => ({ value, index })).sort((a, b) => b.value - a.value);
export const argmax = (values: number[]) => values.reduce((best, value, index, all) => value > all[best] ? index : best, 0);
export const pickedLabels = (values: number[], threshold = 0.5) => values.flatMap((value, index) => value >= threshold ? [index] : []);

export function thresholdMetrics(predictions: Prediction[], label: number, threshold: number) {
  let truePositive = 0;
  let falsePositive = 0;
  let positives = 0;
  for (const item of predictions) {
    const actual = item.actual[label] >= 0.5;
    if (actual) positives++;
    if (item.values[label] >= threshold) {
      if (actual) truePositive++;
      else falsePositive++;
    }
  }
  return {
    truePositive, falsePositive, falseNegative: positives - truePositive,
    precision: divide(truePositive, truePositive + falsePositive), recall: divide(truePositive, positives),
  };
}

export function classification(predictions: Prediction[], labels: number, multi = false, threshold = 0.5) {
  const matrix = Array.from({ length: labels }, () => new Array<number>(labels).fill(0));
  const counts = Array.from({ length: labels }, () => ({ yes: 0, falsePositive: 0, falseNegative: 0, trueNegative: 0 }));
  let correct = 0;
  let topThree = 0;
  const buckets = Array.from({ length: 10 }, () => ({ total: 0, correct: 0, confidence: 0 }));
  const examples = predictions.map(prediction => {
    const order = rank(prediction.values);
    const result = multi ? pickedLabels(prediction.values, threshold) : [order[0]?.index ?? 0];
    const expected = multi ? pickedLabels(prediction.actual) : [argmax(prediction.actual)];
    const matched = result.length === expected.length && result.every(index => expected.includes(index));
    if (!multi && matrix[expected[0]] && result[0] < labels) matrix[expected[0]][result[0]]++;
    const resultSet = new Set(result);
    const expectedSet = new Set(expected);
    counts.forEach((item, index) => {
      if (resultSet.has(index) && expectedSet.has(index)) item.yes++;
      else if (resultSet.has(index)) item.falsePositive++;
      else if (expectedSet.has(index)) item.falseNegative++;
      else item.trueNegative++;
    });
    if (matched) correct++;
    if (order.slice(0, 3).some(item => item.index === expected[0])) topThree++;
    const confidence = Math.max(0, Math.min(1, order[0]?.value ?? 0));
    const bucket = buckets[Math.min(9, Math.floor(confidence * 10))];
    bucket.total++;
    bucket.correct += Number(matched);
    bucket.confidence += confidence;
    const loss = multi
      ? divide(-prediction.values.reduce((sum, value, index) => sum + logProbability(expectedSet.has(index) ? value : 1 - value), 0), labels)
      : -logProbability(prediction.values[expected[0]] ?? 0);
    return { ...prediction, expected, result, confidence, matched, loss };
  });
  const perClass = counts.map(item => {
    const precision = divide(item.yes, item.yes + item.falsePositive);
    const recall = divide(item.yes, item.yes + item.falseNegative);
    return { ...item, precision, recall, f1: divide(2 * precision * recall, precision + recall), support: item.yes + item.falseNegative };
  });
  const observed = perClass.filter(item => item.support);
  const precision = divide(observed.reduce((sum, item) => sum + item.precision, 0), observed.length);
  const recall = divide(observed.reduce((sum, item) => sum + item.recall, 0), observed.length);
  const macroF1 = divide(observed.reduce((sum, item) => sum + item.f1, 0), observed.length);
  const supportTotal = observed.reduce((sum, item) => sum + item.support, 0);
  const weightedF1 = divide(observed.reduce((sum, item) => sum + item.f1 * item.support, 0), supportTotal);
  const yes = counts.reduce((sum, item) => sum + item.yes, 0);
  const falsePosAndNeg = counts.reduce((sum, item) => sum + item.falsePositive + item.falseNegative, 0);
  const calibration = divide(buckets.reduce((sum, item) => sum + Math.abs(item.correct - item.confidence), 0), predictions.length);
  return {
    examples, matrix, perClass, precision, recall, macroF1, weightedF1, microF1: divide(2 * yes, 2 * yes + falsePosAndNeg),
    buckets, calibration, topThree: divide(topThree, predictions.length), accuracy: divide(correct, predictions.length),
  };
}

export function regression(predictions: Prediction[]) {
  const average = divide(predictions.reduce((sum, item) => sum + item.actual[0], 0), predictions.length);
  const examples = predictions.map(item => ({ ...item, residual: item.values[0] - item.actual[0] }));
  const absolute = examples.reduce((sum, item) => sum + Math.abs(item.residual), 0);
  const squared = examples.reduce((sum, item) => sum + item.residual ** 2, 0);
  const total = predictions.reduce((sum, item) => sum + (item.actual[0] - average) ** 2, 0);
  return { examples, mae: divide(absolute, examples.length), rmse: Math.sqrt(divide(squared, examples.length)), r2: total ? 1 - squared / total : null };
}

type ComparablePredictions = { split: Split; current: Prediction[]; baseline: Prediction[] } | { reason: string };

export function comparablePredictions(run: Run, baseline: Run, group = ''): ComparablePredictions {
  if (run.task !== baseline.task || run.datasetHash !== baseline.datasetHash || run.labels.length !== baseline.labels.length ||
    run.labels.some((label, index) => label.id !== baseline.labels[index].id)) {
    return { reason: 'Choose runs trained on the same dataset snapshot and task.' };
  }
  if (!run.evaluatedOn || run.evaluatedOn !== baseline.evaluatedOn) {
    return { reason: 'Evaluate both checkpoints on the same split to compare them.' };
  }
  const current = run.predictions?.filter(item => !group || item.group === group) ?? [];
  const previous = baseline.predictions?.filter(item => !group || item.group === group) ?? [];
  if (!current.length || !previous.length) return { reason: 'Both runs need saved predictions for this view.' };
  const byId = new Map(previous.map(item => [item.sampleId, item]));
  const aligned = current.map(item => byId.get(item.sampleId));
  const numeric = isRegression(run.task);
  if (current.length !== previous.length || byId.size !== previous.length || new Set(current.map(item => item.sampleId)).size !== byId.size ||
    aligned.some((other, index) => {
      const actual = current[index].actual;
      return !other || actual.length !== other.actual.length
        || JSON.stringify(current[index].truth) !== JSON.stringify(other.truth)
        || JSON.stringify(current[index].actualMask) !== JSON.stringify(other.actualMask)
        || actual.some((value, position) => {
        const expected = other.actual[position];
        return numeric ? Math.abs(value - expected) > 1e-9 * Math.max(1, Math.abs(value), Math.abs(expected)) : value !== expected;
      });
    })) return { reason: 'The saved predictions cover different examples or targets.' };
  return { split: run.evaluatedOn, current, baseline: aligned.map(item => item!) };
}
