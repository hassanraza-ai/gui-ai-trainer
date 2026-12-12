import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import { createTeamService } from '../services/team/service';
import { applyReview, reviewBatch, type ReviewAnnotation } from '../src/data/dataset-review';
import { createProject, makeLabel, type Task } from '../src/domain';

test('team service enforces membership, invitation, origin and recipe quotas', async () => {
  const database = new DatabaseSync(':memory:');
  const origin = 'https://forge.example.test';
  const proxyKey = 'test-proxy-secret-not-used-for-deployment';
  const service = createTeamService({ database, origin, proxyKey, recipeLimit: 1 });
  async function call(path: string, subject: string, method = 'GET', body?: unknown, forwarded = true, from = origin) {
    return service(new Request(origin + '/api/team' + path, {
      method, body: body === undefined ? undefined : JSON.stringify(body),
      headers: {
        Origin: from, 'Content-Type': 'application/json', 'X-Forge-Subject': subject,
        ...(forwarded ? { 'X-Forge-Proxy-Key': proxyKey } : {}),
      },
    }));
  }
  try {
    assert.equal((await call('/workspaces', 'owner', 'GET', undefined, false)).status, 401);
    assert.equal((await call('/workspaces', 'owner', 'POST', { name: 'Team' }, true, 'https://somewhere.example.test')).status, 403);
    const created = await call('/workspaces', 'owner', 'POST', { name: 'Team' });
    assert.equal(created.status, 201);
    const { id } = await created.json();
    const workspace = '/workspaces/' + id;
    assert.equal((await call(workspace + '/recipes', 'other')).status, 404);
    assert.equal((await call(workspace + '/invites', 'other', 'POST', { role: 'editor' })).status, 404);

    for (const role of ['viewer', 'editor']) {
      const invited = await call(workspace + '/invites', 'owner', 'POST', { role });
      assert.equal(invited.status, 201);
      const { code } = await invited.json();
      assert.equal((await call('/join', role, 'POST', { code })).status, 200);
      assert.equal((await call('/join', 'unexpected', 'POST', { code })).status, 404);
    }
    const project = createProject('Tiny flowers', 'tabular-classification');
    project.labels = [makeLabel('Iris', 0), makeLabel('Lily', 1)];
    assert.equal((await call(workspace + '/recipes', 'viewer', 'POST', { ...project, version: 1 })).status, 403);
    assert.equal((await call(workspace + '/invites', 'editor', 'POST', { role: 'viewer' })).status, 403);
    const stored = await call(workspace + '/recipes', 'editor', 'POST', { ...project, version: 1, samples: ['private-data'] });
    assert.equal(stored.status, 201);
    const saved = await stored.json();
    const copy = await call(workspace + '/recipes/' + saved.id, 'viewer');
    assert.equal(copy.headers.get('Cache-Control'), 'no-store');
    const recipe = await copy.json();
    assert.equal(recipe.name, 'Tiny flowers');
    assert.equal(recipe.samples, undefined);
    assert.equal(recipe.runs, undefined);

    const presence = workspace + '/presence/' + saved.id;
    assert.equal((await call(presence, 'other', 'POST', {})).status, 404);
    const editing = await call(presence, 'editor', 'POST', { field: 'epochs' });
    assert.deepEqual((await editing.json()).presence, { active: 0, editing: [] });
    const viewing = await call(presence, 'viewer', 'POST', { field: 'learningRate' });
    assert.deepEqual((await viewing.json()).presence, { active: 1, editing: ['epochs'] });
    const other = await call(presence, 'owner', 'POST', {});
    assert.deepEqual((await other.json()).presence, { active: 2, editing: ['epochs'] });
    database.prepare('UPDATE temp.recipe_presence SET seen = 0 WHERE subject = ?').run('viewer');
    const expired = await call(presence, 'owner', 'POST', {});
    assert.deepEqual((await expired.json()).presence, { active: 1, editing: ['epochs'] });

    const edit = workspace + '/recipes/' + saved.id;
    assert.equal((await call(edit, 'viewer', 'PATCH', { key: 'epochs', before: 12, value: 18 })).status, 403);
    assert.equal((await call(edit, 'editor', 'PATCH', { key: 'epochs', before: 12, value: 18 })).status, 200);
    assert.equal((await call(edit, 'owner', 'PATCH', { key: 'batchSize', before: 16, value: 8 })).status, 200);
    const collision = await call(edit, 'owner', 'PATCH', { key: 'epochs', before: 12, value: 32 });
    assert.equal(collision.status, 409);
    const { recipe: latest } = await collision.json();
    assert.equal(latest.config.epochs, 18);
    assert.equal(latest.config.batchSize, 8);

    const base = project.model;
    const [first, second] = base.layers;
    assert.equal(first.type, 'dense');
    assert.equal(second.type, 'dense');
    const wide = { ...base, layers: [{ ...first, units: 64 }, second] };
    const secondEdit = { ...base, layers: [first, { ...second, units: 48 }] };
    const patchModel = (member: string, before: typeof base, value: typeof base) =>
      call(edit, member, 'PATCH', { key: 'model', before, value });

    assert.equal((await patchModel('viewer', base, wide)).status, 403);
    assert.equal((await patchModel('editor', base, wide)).status, 200);
    const merged = await patchModel('owner', base, secondEdit);
    assert.equal(merged.status, 200);
    const after = (await merged.json()).recipe;
    assert.deepEqual(after.model.layers.map((layer: { units: number }) => layer.units), [64, 48]);
    assert.equal(after.config.epochs, 18);
    assert.equal((await patchModel('owner', base, secondEdit)).status, 200);
    const overlap = await patchModel('editor', base, { ...base, layers: [{ ...first, units: 72 }, second] });
    assert.equal(overlap.status, 409);
    assert.match((await overlap.json()).error, /changed layer 1/);
    assert.equal((await patchModel('owner', base, { ...base, layers: [second] })).status, 409);
    assert.equal((await patchModel('owner', base, { ...base, layers: [first, first] })).status, 400);
    const reordered = await patchModel('owner', base, { ...base, layers: [second, first] });
    assert.equal(reordered.status, 200);
    assert.deepEqual((await reordered.json()).recipe.model.layers.map((layer: { units: number }) => layer.units), [48, 64]);

    const review = workspace + '/reviews/' + saved.id;
    const example = { hash: 'a'.repeat(64), name: 'sample.csv', split: 'train' as const, labels: [project.labels[0].id] };
    const publish = { samples: [example] };
    assert.equal((await call(review, 'other')).status, 404);
    assert.equal((await call(review, 'viewer', 'POST', publish)).status, 403);
    assert.equal((await call(review, 'owner', 'POST', { samples: [{ ...example, blob: 'private' }] })).status, 400);
    assert.equal((await call(review, 'owner', 'POST', { samples: [{ ...example, labels: ['unknown'] }] })).status, 400);
    assert.deepEqual(await (await call(review, 'owner', 'POST', publish)).json(), { added: 1, total: 1 });
    const splitPatch = { hash: example.hash, key: 'split', before: 'train', value: 'test' };
    const labelPatch = { hash: example.hash, key: 'labels', before: example.labels, value: [project.labels[1].id] };
    assert.equal((await call(review, 'viewer', 'PATCH', splitPatch)).status, 403);
    assert.equal((await call(review, 'editor', 'PATCH', splitPatch)).status, 200);
    assert.equal((await call(review, 'owner', 'PATCH', labelPatch)).status, 200);
    const stale = await call(review, 'editor', 'PATCH', { ...splitPatch, value: 'val' });
    assert.equal(stale.status, 409);
    assert.equal((await stale.json()).sample.split, 'test');
    assert.deepEqual(await (await call(review, 'owner', 'POST', publish)).json(), { added: 0, total: 1 });
    const shared = reviewBatch.parse(await (await call(review, "viewer")).json()).samples;
    assert.deepEqual(shared, [{ ...example, split: 'test', labels: labelPatch.value }]);
    const local = { ...project, labels: [makeLabel('Iris', 0), makeLabel('Lily', 1)], samples: [{
      ...example, id: 'local', labels: [] as string[], mime: 'application/json', bytes: 20, addedAt: new Date().toISOString(),
    }] };
    const applied = applyReview(local, project, shared);
    assert.deepEqual(applied.samples[0].labels, [local.labels[1].id]);
    assert.equal(applied.samples[0].split, 'test');
    assert.equal(applyReview({ ...local, splitLocked: true }, project, shared).samples[0].split, 'train');

    const runs = workspace + '/runs/' + saved.id;
    const summary = { name: 'Run 1', model: 'MLP', epoch: 3, created: new Date().toISOString(), metric: null };
    assert.equal((await call(runs, 'viewer', 'POST', { source: 'run:3', summary })).status, 403);
    assert.equal((await call(runs, 'editor', 'POST', { source: 'run:3', summary: { ...summary, assets: ['private'] } })).status, 400);
    const posted = await call(runs, 'editor', 'POST', { source: 'run:3', summary });
    assert.equal(posted.status, 201);
    const { id: runId } = await posted.json();
    assert.deepEqual(await (await call(runs, 'editor', 'POST', { source: 'run:3', summary })).json(), { id: runId });
    const thread = workspace + '/comments/' + runId;
    assert.equal((await call(thread, 'other')).status, 404);
    const annotated = await call(thread, 'viewer', 'POST', { text: ' Check the validation split. ' });
    assert.equal(annotated.status, 201);
    const comment = await annotated.json();
    const threadData = await (await call(thread, 'editor')).json();
    assert.deepEqual(threadData.comments, [{ ...comment, text: 'Check the validation split.', canDelete: false }]);
    assert.equal((await call(thread, 'editor', 'DELETE', { id: comment.id })).status, 404);
    assert.equal((await call(thread, 'owner', 'DELETE', { id: comment.id })).status, 204);
    assert.equal((await (await call(thread, 'viewer')).json()).comments.length, 0);

    const full = await call(workspace + '/recipes', 'owner', 'POST', { ...project, version: 1 });
    assert.equal(full.status, 409);
    assert.equal((await call(workspace + '/recipes/' + saved.id, 'editor', 'DELETE')).status, 403);
    assert.equal((await call(workspace + '/members', 'owner', 'DELETE', { subject: 'editor' })).status, 204);
    assert.equal((await call(workspace + '/recipes', 'editor')).status, 404);
    const revoked = await call(presence, 'owner', 'POST', {});
    assert.deepEqual((await revoked.json()).presence, { active: 0, editing: [] });
    assert.equal((await call(workspace + '/recipes/' + saved.id, 'owner', 'DELETE')).status, 204);
    assert.equal((await call(workspace + '/recipes', 'owner', 'POST', { ...project, version: 1 })).status, 201);
    assert.equal((await call(workspace, 'owner', 'DELETE')).status, 204);
    assert.deepEqual(await (await call('/workspaces', 'viewer')).json(), { workspaces: [], recipeLimit: 1 });
    assert.equal(database.prepare('SELECT COUNT(*) AS count FROM recipes').get()!.count, 0);
    assert.equal(database.prepare('SELECT COUNT(*) AS count FROM review_samples').get()!.count, 0);
    assert.equal(database.prepare('SELECT COUNT(*) AS count FROM shared_runs').get()!.count, 0);
  } finally { database.close(); }
});

test('spatial reviews merge separate annotations and reject stale edits to the same item', async () => {
  const database = new DatabaseSync(':memory:');
  const origin = 'https://forge.example.test';
  const proxyKey = 'test-proxy-secret-not-used-for-deployment';
  const service = createTeamService({ database, origin, proxyKey, recipeLimit: 3 });
  async function call(path: string, method = 'GET', body?: unknown) {
    return service(new Request(origin + '/api/team' + path, {
      method, body: body === undefined ? undefined : JSON.stringify(body),
      headers: { Origin: origin, 'Content-Type': 'application/json', 'X-Forge-Subject': 'owner', 'X-Forge-Proxy-Key': proxyKey },
    }));
  }
  try {
    const { id } = await (await call('/workspaces', 'POST', { name: 'Spatial review' })).json();
    const workspace = '/workspaces/' + id;
    const tasks = ['object-detection', 'image-segmentation', 'image-pose'] satisfies Task[];
    for (const task of tasks) {
      const project = createProject(task, task);
      const [first, second] = [makeLabel('first', 0), makeLabel('second', 1)];
      project.labels = [first, second];
      const { id: recipe } = await (await call(workspace + '/recipes', 'POST', { ...project, version: 1 })).json();
      const review = workspace + '/reviews/' + recipe;
      const hash = '2'.repeat(64);
      const make = (index: number, x: number): ReviewAnnotation => {
        const labelId = index === 1 ? first.id : second.id;
        const id = String(index);
        if (task === 'object-detection') return { kind: 'boxes', items: [{ id, labelId, x, y: 0.2, width: 0.1, height: 0.1 }] };
        if (task === 'image-pose') return { kind: 'keypoints', items: [{ labelId, x, y: 0.2 }] };
        return { kind: 'regions', items: [{ id, labelId, points: [{ x, y: 0.2 }, { x: x + 0.1, y: 0.2 }, { x, y: 0.3 }] }] };
      };
      const base = make(1, 0.2);
      const empty = { hash, name: 'image.png', labels: [], split: 'train' as const };
      const patch = (before: ReviewAnnotation | null, value: ReviewAnnotation) =>
        call(review, 'PATCH', { key: 'annotation', hash, before, value });
      assert.equal((await call(review, 'POST', { samples: [{ ...empty, annotation: base }] })).status, 200);
      assert.deepEqual(await (await call(review + '?since=1')).json(), { revision: 1 });
      assert.equal((await patch(base, make(1, 0.3))).status, 200);
      const added = make(2, 0.5);
      const next = { kind: base.kind, items: [...base.items, ...added.items] };
      const merged = await (await call(review, 'PATCH', { key: 'annotation', hash, before: base, value: next })).json();
      assert.deepEqual(merged.sample.annotation.items, [...make(1, 0.3).items, ...added.items]);
      assert.equal((await patch(base, make(1, 0.6))).status, 409);
      assert.equal((await call(review, 'PATCH', { hash, key: 'labels', before: [], value: [first.id] })).status, 400);
      const local = { ...project, labels: [makeLabel('first', 0), makeLabel('second', 1)], samples: [{
        ...empty, id: 'local', mime: 'image/png', bytes: 20, addedAt: new Date().toISOString(),
      }] };
      const stored = await (await call(review)).json();
      const applied = applyReview(local, project, reviewBatch.parse(stored).samples);
      assert.deepEqual(applied.samples[0].labels, local.labels.map(label => label.id));
      assert.equal((await call(workspace + '/recipes/' + recipe, 'DELETE')).status, 204);
    }
    assert.equal(database.prepare('SELECT COUNT(*) AS count FROM review_annotations').get()!.count, 0);
  } finally { database.close(); }
});
