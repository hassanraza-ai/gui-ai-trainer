import { createHash, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';
import { z } from 'zod';
import { annotationKind, reviewAnnotation, reviewBatch, reviewBytes, reviewLimit, reviewPatch, reviewSample, type ReviewAnnotation } from '../../src/data/dataset-review';
import { commentText, reviewId, runReview } from '../../src/data/run-review';
import { model, parseRecipe } from '../../src/data/schema';

import { AnnotationConflict, mergeAnnotations } from './annotation-merge';
import { mergeModel, ModelConflict } from './model-merge';

export type MarketplaceHandler = (request: Request, path: string, subject: string) => Promise<Response>;
export type TeamOptions = {
  database: DatabaseSync; origin: string; proxyKey: string; recipeLimit: number; marketplace?: MarketplaceHandler;
};
const maxBody = 96 * 1024;
const presenceLifetime = 30_000;
const headers = { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' };
export const json = (value: unknown, status = 200) => Response.json(value, { status, headers });
const memberRole = z.enum(['editor', 'viewer']);
const recipeSetting = z.enum(['epochs', 'batchSize', 'learningRate', 'seed']);
const presenceField = z.enum([...recipeSetting.options, 'model']);
const sharedModel = model.refine(value => new Set(value.layers.map(layer => layer.id)).size === value.layers.length);
const recipePatch = z.union([
  z.object({ key: recipeSetting, before: z.number(), value: z.number() }),
  z.object({ key: z.literal('model'), before: sharedModel, value: sharedModel }),
]);
const id = /^[\da-f]{8}-[\da-f]{4}-[\da-f]{4}-[\da-f]{4}-[\da-f]{12}$/;
const inviteCode = /^[a-f0-9]{48}$/;

export class TeamError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}

export async function readPayload(request: Request, maxBytes = maxBody) {
  if (!request.body) throw new TeamError(400, 'A request body is required.');
  const stream = request.body.getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const { done, value } = await stream.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxBytes) {
        await stream.cancel();
        throw new TeamError(413, 'The request body is too large.');
      }
      parts.push(value);
    }
  } finally { stream.releaseLock(); }
  return Buffer.concat(parts, size);
}

export async function body(request: Request, maxBytes = maxBody) {
  if (request.headers.get('content-type')?.split(';')[0].trim() !== 'application/json') throw new TeamError(415, 'Use application/json.');
  const payload = await readPayload(request, maxBytes);
  try { return JSON.parse(payload.toString('utf8')) as unknown; }
  catch { throw new TeamError(400, 'The request body is invalid JSON.'); }
}

const hashInvite = (code: string) => createHash('sha256').update(code).digest('hex');

export function createTeamService({ database, origin, proxyKey, recipeLimit, marketplace }: TeamOptions) {
  if (Buffer.byteLength(proxyKey) < 32) throw new Error('Forge team service requires a proxy key of at least 32 bytes.');
  const site = new URL(origin);
  if (site.origin !== origin || (site.protocol !== 'https:' && site.hostname !== '127.0.0.1')) throw new Error('Set FORGE_TEAM_ORIGIN to the public HTTPS origin.');
  if (!Number.isInteger(recipeLimit) || recipeLimit < 1 || recipeLimit > 500) throw new Error('Recipe quota must be between 1 and 500.');
  const expectedKey = Buffer.from(proxyKey);
  database.exec(`
    PRAGMA busy_timeout = 3000;
    PRAGMA foreign_keys = ON;
    PRAGMA journal_mode = WAL;
    PRAGMA temp_store = MEMORY;
    CREATE TABLE IF NOT EXISTS workspaces (id TEXT PRIMARY KEY, name TEXT NOT NULL, owner TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS workspace_owners ON workspaces(owner);
    CREATE TABLE IF NOT EXISTS members (
      workspace TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
      subject TEXT NOT NULL, role TEXT NOT NULL CHECK (role IN ('owner', 'editor', 'viewer')),
      PRIMARY KEY (workspace, subject)
    );
    CREATE INDEX IF NOT EXISTS workspaces_by_member ON members(subject);
    CREATE TABLE IF NOT EXISTS recipes (
      id TEXT PRIMARY KEY, workspace TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
      name TEXT NOT NULL, data TEXT NOT NULL, created TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS recipes_by_workspace ON recipes(workspace, created);
    CREATE TABLE IF NOT EXISTS review_samples (
      recipe TEXT NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
      hash TEXT NOT NULL, name TEXT NOT NULL, labels TEXT NOT NULL,
      split TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
      PRIMARY KEY (recipe, hash)
    );
    CREATE TABLE IF NOT EXISTS review_revisions (
      recipe TEXT PRIMARY KEY REFERENCES recipes(id) ON DELETE CASCADE, revision INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS review_annotations (
      recipe TEXT NOT NULL, hash TEXT NOT NULL, value TEXT NOT NULL,
      PRIMARY KEY (recipe, hash),
      FOREIGN KEY (recipe, hash) REFERENCES review_samples(recipe, hash) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS shared_runs (
      id TEXT PRIMARY KEY, recipe TEXT NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
      source TEXT NOT NULL, value TEXT NOT NULL, UNIQUE(recipe, source)
    );
    CREATE INDEX IF NOT EXISTS shared_runs_by_recipe ON shared_runs(recipe);
    CREATE TABLE IF NOT EXISTS run_comments (
      id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES shared_runs(id) ON DELETE CASCADE,
      author TEXT NOT NULL, text TEXT NOT NULL, created TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS comments_by_run ON run_comments(run, created, id);
    CREATE TABLE IF NOT EXISTS invites (
      hash TEXT PRIMARY KEY, workspace TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
      role TEXT NOT NULL CHECK (role IN ('editor', 'viewer')), expires INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS invites_by_workspace ON invites(workspace);
    CREATE TEMP TABLE IF NOT EXISTS recipe_presence (
      recipe TEXT NOT NULL, subject TEXT NOT NULL, field TEXT, seen INTEGER NOT NULL,
      PRIMARY KEY (recipe, subject)
    );
    CREATE INDEX IF NOT EXISTS temp.presence_by_seen ON recipe_presence(seen);
  `);

  function transaction<T>(operation: () => T): T {
    database.exec('BEGIN IMMEDIATE');
    try {
      const result = operation();
      database.exec('COMMIT');
      return result;
    } catch (error) {
      database.exec('ROLLBACK');
      throw error;
    }
  }

  function requireRole(workspace: string, subject: string, required: 'owner' | 'editor' | 'viewer' = 'viewer') {
    const row = database.prepare('SELECT role FROM members WHERE workspace = ? AND subject = ?').get(workspace, subject);
    if (!row) throw new TeamError(404, 'Workspace not found.');
    if (required === 'owner' && row.role !== 'owner' || required === 'editor' && row.role === 'viewer') {
      throw new TeamError(403, 'Your workspace role does not allow this change.');
    }
    return row.role;
  }

  function recipeData(input: unknown) {
    try {
      const { name, task, labels, model, config, augment, graph } = parseRecipe(input);
      if (!sharedModel.safeParse(model).success) throw new Error('Invalid layers');
      return { version: 1, name, task, labels, model, config, augment, graph };
    } catch { throw new TeamError(400, 'The recipe settings are invalid.'); }
  }

  return async function handle(request: Request) {
    const supplied = Buffer.from(request.headers.get('X-Forge-Proxy-Key') ?? '');
    const subject = request.headers.get('X-Forge-Subject') ?? '';
    const method = request.method;
    const path = new URL(request.url).pathname;
    if (supplied.length !== expectedKey.length || !timingSafeEqual(expectedKey, supplied)) return json({ error: 'Sign in to your team account.' }, 401);
    const marketPrefix = '/api/team/marketplace/';
    const marketPath = marketplace && path.startsWith(marketPrefix) ? path.slice(marketPrefix.length) : undefined;
    const publicCatalog = marketPath === 'catalog' && method === 'GET';
    const webhook = marketPath === 'stripe' && method === 'POST';
    if (!publicCatalog && !webhook && (!subject || subject.length > 200 || /[\x00-\x1f\x7f,]/.test(subject))) {
      return json({ error: 'Sign in to your team account.' }, 401);
    }
    if (!webhook && method !== 'GET' && request.headers.get('origin') !== origin) return json({ error: 'The request origin did not match Forge.' }, 403);
    try {
      if (marketplace && marketPath !== undefined) return await marketplace(request, marketPath, subject);
      if (path === '/api/team/workspaces' && method === 'GET') {
        const list = database.prepare(`SELECT w.id, w.name, m.role,
          (SELECT COUNT(*) FROM recipes r WHERE r.workspace = w.id) AS recipeCount
          FROM members m JOIN workspaces w ON m.workspace = w.id WHERE m.subject = ? ORDER BY w.name`).all(subject);
        return json({ workspaces: list, recipeLimit });
      }
      if (path === '/api/team/workspaces' && method === 'POST') {
        const { name } = z.object({ name: z.string().trim().min(1).max(80) }).parse(await body(request));
        const workspace = randomUUID();
        return transaction(() => {
          const count = Number(database.prepare('SELECT COUNT(*) AS total FROM workspaces WHERE owner = ?').get(subject)!.total);
          if (count >= 10) throw new TeamError(409, 'This account owns the maximum of 10 workspaces.');
          database.prepare('INSERT INTO workspaces VALUES (?, ?, ?)').run(workspace, name, subject);
          database.prepare("INSERT INTO members VALUES (?, ?, 'owner')").run(workspace, subject);
          return json({ id: workspace, name, role: 'owner', recipeCount: 0 }, 201);
        });
      }
      if (path === '/api/team/join' && method === 'POST') {
        const { code } = z.object({ code: z.string().trim().regex(inviteCode) }).parse(await body(request));
        return transaction(() => {
          const hash = hashInvite(code);
          const invite = database.prepare('SELECT workspace, role FROM invites WHERE hash = ? AND expires > ?').get(hash, Date.now());
          if (!invite) throw new TeamError(404, 'This invite has expired or has already been used.');
          const workspace = String(invite.workspace);
          const members = Number(database.prepare('SELECT COUNT(*) AS total FROM members WHERE workspace = ?').get(workspace)!.total);
          if (members >= 50) throw new TeamError(409, 'This workspace has reached its member limit.');
          database.prepare('INSERT OR IGNORE INTO members VALUES (?, ?, ?)').run(workspace, subject, invite.role!);
          database.prepare('DELETE FROM invites WHERE hash = ?').run(hash);
          return json({ id: workspace });
        });
      }
      const [, api, team, collection, workspace, resource, item, ...extra] = path.split('/');
      if (api !== 'api' || team !== 'team' || collection !== 'workspaces' || !id.test(workspace) || extra.length) throw new TeamError(404, 'Resource not found.');
      if (resource === 'recipes' && !item && method === 'GET') {
        requireRole(workspace, subject);
        return json(database.prepare('SELECT id, name, created FROM recipes WHERE workspace = ? ORDER BY created DESC, id DESC').all(workspace));
      }
      if (resource === 'recipes' && !item && method === 'POST') {
        requireRole(workspace, subject, 'editor');
        const recipe = recipeData(await body(request));
        const created = new Date().toISOString();
        const recipeId = randomUUID();
        return transaction(() => {
          requireRole(workspace, subject, 'editor');
          const count = Number(database.prepare('SELECT COUNT(*) AS total FROM recipes WHERE workspace = ?').get(workspace)!.total);
          if (count >= recipeLimit) throw new TeamError(409, 'This workspace has reached its recipe quota.');
          database.prepare('INSERT INTO recipes VALUES (?, ?, ?, ?, ?)').run(recipeId, workspace, recipe.name, JSON.stringify(recipe), created);
          return json({ id: recipeId, name: recipe.name, created }, 201);
        });
      }
      if (resource === 'runs' && id.test(item ?? '') && ['GET', 'POST'].includes(method)) {
        requireRole(workspace, subject, method === 'POST' ? 'editor' : 'viewer');
        if (!database.prepare('SELECT 1 FROM recipes WHERE workspace = ? AND id = ?').get(workspace, item)) throw new TeamError(404, 'Recipe not found.');
        if (method === 'GET') {
          const rows = database.prepare('SELECT id, value FROM shared_runs WHERE recipe = ? ORDER BY rowid DESC').all(item);
          return json({ runs: rows.map(row => ({ id: row.id, ...runReview.parse(JSON.parse(String(row.value))) })) });
        }
        const { source, summary } = z.strictObject({ source: z.string().regex(/^[a-zA-Z0-9_-]{1,128}:\d{1,3}$/), summary: runReview }).parse(await body(request));
        return transaction(() => {
          requireRole(workspace, subject, 'editor');
          if (!database.prepare('SELECT 1 FROM recipes WHERE workspace = ? AND id = ?').get(workspace, item)) throw new TeamError(404, 'Recipe not found.');
          const serialized = JSON.stringify(summary);
          const existing = database.prepare('SELECT id, value FROM shared_runs WHERE recipe = ? AND source = ?').get(item, source);
          if (existing) {
            if (existing.value === serialized) return json({ id: existing.id });
            throw new TeamError(409, 'This checkpoint review already has a published summary. Share a new run.');
          }
          const count = Number(database.prepare('SELECT COUNT(*) AS total FROM shared_runs WHERE recipe = ?').get(item)?.total);
          if (count >= 100) throw new TeamError(409, 'This recipe has 100 shared runs.');
          const runId = randomUUID();
          database.prepare('INSERT INTO shared_runs VALUES (?, ?, ?, ?)').run(runId, item, source, serialized);
          return json({ id: runId }, 201);
        });
      }
      if (resource === 'comments' && id.test(item ?? '') && ['GET', 'POST', 'DELETE'].includes(method)) {
        const role = requireRole(workspace, subject);
        const getRun = () => database.prepare(`SELECT sr.id, sr.recipe, sr.value FROM shared_runs sr
          JOIN recipes r ON r.id = sr.recipe WHERE r.workspace = ? AND sr.id = ?`).get(workspace, item);
        const run = getRun();
        if (!run) throw new TeamError(404, 'Run review not found.');
        if (method === 'GET') {
          const rows = database.prepare('SELECT id, author, text, created FROM run_comments WHERE run = ? ORDER BY created, id').all(item);
          return json({ run: { id: run.id, ...runReview.parse(JSON.parse(String(run.value))) },
            comments: rows.map(row => ({ ...row, canDelete: role === 'owner' || row.author === subject })) });
        }
        const incoming = await body(request);
        return transaction(() => {
          const currentRole = requireRole(workspace, subject);
          if (!getRun()) throw new TeamError(404, 'Run review not found.');
          if (method === 'DELETE') {
            const { id: comment } = z.strictObject({ id: reviewId }).parse(incoming);
            const removed = currentRole === 'owner'
              ? database.prepare('DELETE FROM run_comments WHERE run = ? AND id = ?').run(item, comment)
              : database.prepare('DELETE FROM run_comments WHERE run = ? AND id = ? AND author = ?').run(item, comment, subject);
            if (!removed.changes) throw new TeamError(404, 'Comment not found.');
            return new Response(null, { status: 204, headers });
          }
          const { text } = z.strictObject({ text: commentText }).parse(incoming);
          const count = Number(database.prepare('SELECT COUNT(*) AS total FROM run_comments WHERE run = ?').get(item)?.total);
          if (count >= 200) throw new TeamError(409, 'This run review has 200 comments.');
          const comment = { id: randomUUID(), author: subject, text, created: new Date().toISOString(), canDelete: true };
          database.prepare('INSERT INTO run_comments VALUES (?, ?, ?, ?, ?)').run(comment.id, item, subject, text, comment.created);
          return json(comment, 201);
        });
      }
      if (resource === 'reviews' && id.test(item ?? '') && ['GET', 'POST', 'PATCH'].includes(method)) {
        requireRole(workspace, subject, method === 'GET' ? 'viewer' : 'editor');
        const stored = database.prepare('SELECT data FROM recipes WHERE workspace = ? AND id = ?').get(workspace, item);
        if (!stored) throw new TeamError(404, 'Recipe not found.');
        const recipe = recipeData(JSON.parse(String(stored.data)));
        const kind = annotationKind(recipe.task);
        const allowedLabels = new Set(recipe.labels.map(label => label.id));
        const canonicalLabels = (labels: string[]) => {
          const selected = recipe.labels.filter(label => labels.includes(label.id)).map(label => label.id);
          if ((kind && labels.length) || labels.length !== selected.length || (recipe.task !== 'image-multilabel' && labels.length > 1)) {
            throw new TeamError(400, 'Choose labels defined in this shared recipe.');
          }
          return JSON.stringify(selected);
        };
        function validateAnnotation(annotation: ReviewAnnotation) {
          if (kind !== annotation.kind || annotation.items.some(shape => !allowedLabels.has(shape.labelId))) {
            throw new TeamError(400, 'Use annotations and labels defined for this shared recipe.');
          }
          return annotation;
        }
        function writeAnnotation(hash: string, annotation: ReviewAnnotation) {
          database.prepare(`INSERT INTO review_annotations VALUES (?, ?, ?)
            ON CONFLICT(recipe, hash) DO UPDATE SET value = excluded.value`).run(item, hash, JSON.stringify(annotation));
        }
        function bumpReviewRevision() {
          database.prepare(`INSERT INTO review_revisions VALUES (?, 1)
            ON CONFLICT(recipe) DO UPDATE SET revision = revision + 1`).run(item);
        }
        function checkAnnotationBudget() {
          const row = database.prepare('SELECT SUM(length(CAST(value AS BLOB))) AS bytes FROM review_annotations WHERE recipe = ?').get(item);
          if (Number(row?.bytes) > reviewBytes) throw new TeamError(409, 'This review exceeds its shared annotation storage limit.');
        }
        const parseRow = (row: Record<string, unknown>) => reviewSample.parse({
          ...row, labels: JSON.parse(String(row.labels)), annotation: row.annotation ? JSON.parse(String(row.annotation)) : undefined,
        });
        const reviewRows = `SELECT s.hash, s.name, s.labels, s.split, a.value AS annotation
          FROM review_samples s LEFT JOIN review_annotations a ON s.recipe = a.recipe AND s.hash = a.hash
          WHERE s.recipe = ?`;
        if (method === 'GET') {
          const since = new URL(request.url).searchParams.get('since');
          const revision = Number(database.prepare('SELECT revision FROM review_revisions WHERE recipe = ?').get(item)?.revision ?? 0);
          if (since === String(revision)) return json({ revision });
          const rows = database.prepare(`${reviewRows} ORDER BY s.name, s.hash`).all(item);
          return json({ samples: rows.map(parseRow), ...(since === null ? {} : { revision }) });
        }
        if (method === 'POST') {
          const { samples } = reviewBatch.parse(await body(request, reviewBytes + 512 * 1024));
          return transaction(() => {
            requireRole(workspace, subject, 'editor');
            if (!database.prepare('SELECT 1 FROM recipes WHERE workspace = ? AND id = ?').get(workspace, item)) throw new TeamError(404, 'Recipe not found.');
            const statement = database.prepare('INSERT OR IGNORE INTO review_samples VALUES (?, ?, ?, ?, ?)');
            let added = 0;
            for (const sample of samples) {
              const annotation = sample.annotation && validateAnnotation(sample.annotation);
              const inserted = Number(statement.run(item, sample.hash, sample.name, canonicalLabels(sample.labels), sample.split).changes);
              added += inserted;
              if (inserted && annotation) writeAnnotation(sample.hash, annotation);
            }
            const total = Number(database.prepare('SELECT COUNT(*) AS total FROM review_samples WHERE recipe = ?').get(item)!.total);
            if (total > reviewLimit) throw new TeamError(409, `A shared review supports up to ${reviewLimit} examples.`);
            checkAnnotationBudget();
            if (added) bumpReviewRevision();
            return json({ added, total });
          });
        }
        const patch = reviewPatch.parse(await body(request, reviewBytes));
        return transaction(() => {
          requireRole(workspace, subject, 'editor');
          const row = database.prepare(`${reviewRows} AND s.hash = ?`).get(item, patch.hash);
          if (!row) throw new TeamError(404, 'Review example not found.');
          if (patch.key === 'annotation') {
            const sample = parseRow(row);
            if (patch.before) validateAnnotation(patch.before);
            const proposed = validateAnnotation(patch.value);
            try {
              const annotation = reviewAnnotation.parse(mergeAnnotations(patch.before, proposed, sample.annotation));
              if (JSON.stringify(annotation) !== row.annotation) {
                writeAnnotation(patch.hash, annotation);
                checkAnnotationBudget();
                bumpReviewRevision();
              }
              return json({ sample: { ...sample, annotation } });
            } catch (error) {
              if (error instanceof AnnotationConflict) return json({ error: error.message, sample }, 409);
              throw error;
            }
          }
          const current = row[patch.key];
          const before = patch.key === 'labels' ? canonicalLabels(patch.before) : patch.before;
          const next = patch.key === 'labels' ? canonicalLabels(patch.value) : patch.value;
          if (current !== before && current !== next) {
            return json({ error: 'Another editor changed this field.', sample: parseRow(row) }, 409);
          }
          if (current !== next) {
            if (patch.key === 'labels') database.prepare('UPDATE review_samples SET labels = ? WHERE recipe = ? AND hash = ?').run(next, item, patch.hash);
            else database.prepare('UPDATE review_samples SET split = ? WHERE recipe = ? AND hash = ?').run(next, item, patch.hash);
            bumpReviewRevision();
          }
          return json({ sample: parseRow({ ...row, [patch.key]: next }) });
        });
      }
      if (resource === 'presence' && id.test(item ?? '') && method === 'POST') {
        requireRole(workspace, subject);
        const { field } = z.object({ field: presenceField.optional() }).parse(await body(request));
        const role = requireRole(workspace, subject);
        const record = database.prepare('SELECT data FROM recipes WHERE workspace = ? AND id = ?').get(workspace, item);
        if (!record) throw new TeamError(404, 'Recipe not found.');
        const now = Date.now();
        database.prepare('DELETE FROM recipe_presence WHERE seen < ?').run(now - presenceLifetime);
        database.prepare(`INSERT INTO recipe_presence VALUES (?, ?, ?, ?)
          ON CONFLICT(recipe, subject) DO UPDATE SET field = excluded.field, seen = excluded.seen`)
          .run(item, subject, role === 'viewer' ? null : field ?? null, now);
        const others = database.prepare(`SELECT CASE WHEN m.role = 'viewer' THEN NULL ELSE p.field END AS field FROM recipe_presence p
          JOIN members m ON p.subject = m.subject AND m.workspace = ?
          WHERE p.recipe = ? AND p.subject != ?`).all(workspace, item, subject);
        const editing = [...new Set(others.flatMap(row => typeof row.field === 'string' ? [row.field] : []))];
        return json({ recipe: recipeData(JSON.parse(String(record.data))), presence: { active: others.length, editing } });
      }
      if (resource === 'recipes' && id.test(item ?? '') && method === 'PATCH') {
        requireRole(workspace, subject, 'editor');
        const patch = recipePatch.parse(await body(request));
        return transaction(() => {
          requireRole(workspace, subject, 'editor');
          const stored = database.prepare('SELECT data FROM recipes WHERE workspace = ? AND id = ?').get(workspace, item);
          if (!stored) throw new TeamError(404, 'Recipe not found.');
          const recipe = recipeData(JSON.parse(String(stored.data)));
          let next: typeof recipe;
          if (patch.key === 'model') {
            try { next = recipeData({ ...recipe, model: mergeModel(patch.before, patch.value, recipe.model) }); }
            catch (error) {
              if (error instanceof ModelConflict) return json({ error: error.message, recipe }, 409);
              throw error;
            }
          } else {
            const { key, before, value } = patch;
            if (recipe.config[key] !== before && recipe.config[key] !== value) {
              return json({ error: 'Another editor changed this field.', recipe }, 409);
            }
            next = recipeData({ ...recipe, config: { ...recipe.config, [key]: value } });
          }
          database.prepare('UPDATE recipes SET data = ? WHERE workspace = ? AND id = ?').run(JSON.stringify(next), workspace, item);
          return json({ recipe: next });
        });
      }
      if (resource === 'recipes' && id.test(item ?? '') && (method === 'GET' || method === 'DELETE')) {
        if (method === 'GET') {
          requireRole(workspace, subject);
          const recipe = database.prepare('SELECT data FROM recipes WHERE workspace = ? AND id = ?').get(workspace, item);
          if (!recipe) throw new TeamError(404, 'Recipe not found.');
          return json(JSON.parse(String(recipe.data)));
        }
        return transaction(() => {
          requireRole(workspace, subject, 'owner');
          const result = database.prepare('DELETE FROM recipes WHERE workspace = ? AND id = ?').run(workspace, item);
          if (!result.changes) throw new TeamError(404, 'Recipe not found.');
          return new Response(null, { status: 204, headers });
        });
      }
      if (resource === 'invites' && !item && method === 'POST') {
        requireRole(workspace, subject, 'owner');
        const { role } = z.object({ role: memberRole }).parse(await body(request));
        return transaction(() => {
          requireRole(workspace, subject, 'owner');
          database.prepare('DELETE FROM invites WHERE expires <= ?').run(Date.now());
          const count = Number(database.prepare('SELECT COUNT(*) AS total FROM invites WHERE workspace = ?').get(workspace)!.total);
          if (count >= 10) throw new TeamError(409, 'This workspace has ten outstanding invites.');
          const code = randomBytes(24).toString('hex');
          const expires = Date.now() + 24 * 60 * 60 * 1000;
          database.prepare('INSERT INTO invites VALUES (?, ?, ?, ?)').run(hashInvite(code), workspace, role, expires);
          return json({ code, expires }, 201);
        });
      }
      if (resource === 'members' && !item && method === 'GET') {
        requireRole(workspace, subject, 'owner');
        return json(database.prepare('SELECT subject, role FROM members WHERE workspace = ? ORDER BY role, subject').all(workspace));
      }
      if (resource === 'members' && !item && method === 'DELETE') {
        requireRole(workspace, subject, 'owner');
        const { subject: member } = z.object({ subject: z.string().min(1).max(200) }).parse(await body(request));
        return transaction(() => {
          requireRole(workspace, subject, 'owner');
          const result = database.prepare("DELETE FROM members WHERE workspace = ? AND subject = ? AND role <> 'owner'").run(workspace, member);
          if (!result.changes) throw new TeamError(404, 'Removable member not found.');
          return new Response(null, { status: 204, headers });
        });
      }
      if (!resource && method === 'DELETE') {
        return transaction(() => {
          requireRole(workspace, subject, 'owner');
          database.prepare('DELETE FROM workspaces WHERE id = ?').run(workspace);
          return new Response(null, { status: 204, headers });
        });
      }
      throw new TeamError(404, 'Resource not found.');
    } catch (cause) {
      if (cause instanceof TeamError) return json({ error: cause.message }, cause.status);
      if (cause instanceof z.ZodError || cause instanceof URIError) return json({ error: 'The submitted workspace data is invalid.' }, 400);
      console.error('Forge team request failed at', method, path, cause instanceof Error ? cause.name : typeof cause);
      return json({ error: 'The team service could not complete the request.' }, 500);
    }
  };
}
