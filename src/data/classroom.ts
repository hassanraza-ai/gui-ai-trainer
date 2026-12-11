import { strFromU8, unzipSync } from 'fflate';
import { z } from 'zod';
import { datasetHash } from './dataset';
import { db, digest } from './db';
import { projectFromTemplate, templates, type Template } from './templates';

export const classroomTemplates = templates.filter(item => ['flowers', 'energy', 'shapes'].includes(item.id));
const classroom = z.string().regex(/^1~[a-z]+~[0-9]{1,10}$/);
const checkedSeed = z.int().min(0).max(2147483600);

export function readAssignment(fragment: string) {
  const code = classroom.parse(fragment);
  const [, templateId, seedValue] = code.split('~');
  const template = classroomTemplates.find(item => item.id === templateId);
  if (!template) throw new Error('This classroom assignment uses an unavailable dataset.');
  return { code, template, seed: checkedSeed.parse(Number(seedValue)) };
}

export function assignmentLink(id: Template['id'], seed: number) {
  const { code } = readAssignment(`1~${id}~${String(seed)}`);
  const link = new URL('./', location.href);
  link.hash = `assignment=${code}`;
  return link.href;
}

export async function projectFromAssignment(fragment: string) {
  const { code, template, seed } = readAssignment(fragment);
  const project = await projectFromTemplate(template);
  const labels = project.labels.map((label, index) => ({ ...label, id: `classroom_${template.id}_${index}` }));
  const ids = new Map(project.labels.map((label, index) => [label.id, labels[index].id]));
  const samples = project.samples.map(sample => ({ ...sample, labels: sample.labels.map(id => ids.get(id)!) }));
  const result = { ...project, labels, samples, splitLocked: true, config: { ...project.config, seed } };
  return { ...result, assignment: { code, seed, datasetHash: await datasetHash(result) } };
}

const summary = z.object({
  assignment: z.object({ code: classroom, seed: checkedSeed, datasetHash: z.string().regex(/^[a-f0-9]{64}$/) }),
  datasetHash: z.string().regex(/^[a-f0-9]{64}$/),
  settings: z.object({ seed: checkedSeed }),
  metrics: z.array(z.object({ epoch: z.int().positive(), valLoss: z.number().nullable(), valScore: z.number().nullable() })).min(1).max(200),
  project: z.string().max(80), run: z.string().max(100),
});
const record = summary.extend({
  filename: z.string().max(255), id: z.string().regex(/^[a-f0-9]{64}$/), grade: z.number().min(0).max(100).optional(),
});
export type Submission = z.infer<typeof record>;
const classroomPrefix = 'classroom-result:';

export async function readSubmission(file: File): Promise<Submission> {
  if (file.size > 2 * 1024 ** 2) throw new Error('Choose a Forge result bundle under 2 MB.');
  const bytes = await file.arrayBuffer();
  const archive = unzipSync(new Uint8Array(bytes), {
    filter: item => item.name === 'run.json' && item.originalSize <= 256 * 1024,
  });
  if (!archive['run.json']) throw new Error('This ZIP does not contain a Forge run.');
  const result = summary.safeParse(JSON.parse(strFromU8(archive['run.json'])));
  if (!result.success) throw new Error('This run does not contain valid classroom results.');
  const value = result.data;
  const assigned = readAssignment(value.assignment.code);
  if (assigned.seed !== value.settings.seed || assigned.seed !== value.assignment.seed || value.assignment.datasetHash !== value.datasetHash) {
    throw new Error('The reported seed or dataset differs from the assignment.');
  }
  return record.parse({ ...value, filename: file.name, id: await digest(bytes) });
}

export function bestValidationLoss(submission: Submission) {
  const values = submission.metrics.flatMap(point => point.valLoss === null ? [] : [point.valLoss]);
  return values.length ? Math.min(...values) : undefined;
}

export async function classroomSubmissions() {
  const rows = await db.preferences.where('key').startsWith(classroomPrefix).toArray();
  return rows.flatMap(row => {
    try { return [record.parse(JSON.parse(row.value))]; }
    catch { return []; }
  }).sort((left, right) => left.filename.localeCompare(right.filename));
}

export async function saveClassroomSubmissions(submissions: Submission[]) {
  await db.transaction('rw', db.preferences, async () => {
    const saved = await db.preferences.where('key').startsWith(classroomPrefix).primaryKeys();
    const existing = new Set(saved);
    const fresh = submissions.filter(item => {
      const key = classroomPrefix + item.id;
      if (existing.has(key)) return false;
      existing.add(key);
      return true;
    });
    if (existing.size > 200) throw new Error('Keep up to 200 classroom submissions. Remove reviewed entries to add more.');
    await db.preferences.bulkAdd(fresh.map(item => ({ key: classroomPrefix + item.id, value: JSON.stringify(item) })));
  });
}

export async function gradeSubmission(id: string, grade?: number) {
  await db.transaction('rw', db.preferences, async () => {
    const key = classroomPrefix + id;
    const previous = await db.preferences.get(key);
    if (!previous) throw new Error('This submission is no longer in the gradebook.');
    const item = record.parse({ ...JSON.parse(previous.value), grade });
    await db.preferences.put({ key, value: JSON.stringify(item) });
  });
}

export function removeSubmission(id: string) {
  return db.preferences.delete(classroomPrefix + id);
}
