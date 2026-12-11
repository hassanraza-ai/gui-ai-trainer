import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import { createTeamService } from '../services/team/service';
import { createProject } from '../src/domain';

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

    const full = await call(workspace + '/recipes', 'owner', 'POST', { ...project, version: 1 });
    assert.equal(full.status, 409);
    assert.equal((await call(workspace + '/recipes/' + saved.id, 'editor', 'DELETE')).status, 403);
    assert.equal((await call(workspace + '/members', 'owner', 'DELETE', { subject: 'editor' })).status, 204);
    assert.equal((await call(workspace + '/recipes', 'editor')).status, 404);
    assert.equal((await call(workspace + '/recipes/' + saved.id, 'owner', 'DELETE')).status, 204);
    assert.equal((await call(workspace + '/recipes', 'owner', 'POST', { ...project, version: 1 })).status, 201);
    assert.equal((await call(workspace, 'owner', 'DELETE')).status, 204);
    assert.deepEqual(await (await call('/workspaces', 'viewer')).json(), { workspaces: [], recipeLimit: 1 });
    assert.equal(database.prepare('SELECT COUNT(*) AS count FROM recipes').get()!.count, 0);
  } finally { database.close(); }
});
