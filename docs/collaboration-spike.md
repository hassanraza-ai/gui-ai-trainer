# Real-time collaboration spike

Forge can test collaborative recipe editing without putting example data or training runs on the network. Start with two tabs in one browser storage partition to check how field-level edits, local persistence, and undo interact. A separate opt-in room service would be needed to evaluate editing across devices. The isolated Yjs merge probe below passed. Cross-device room integration remains a separate milestone.

## Where collaboration fits

- The workspace loads project records from IndexedDB when the editor opens. Each tab maintains its own project array, undo history, per-project write counters, and pending promise. Saves write a complete project record. The counters order writes within one tab, so a later save from a stale tab can overwrite an independent edit from another tab. A cross-tab change notification can refresh the UI. Safe writes also need a transaction that reads the current record and applies a field change or detects a stale revision. [Workspace state and persistence](../src/data/workspace.ts) · [Dexie live queries](https://dexie.org/docs/liveQuery())
- The project record contains dataset references and run metadata. Example bytes live in SHA-256-addressed local storage. Forge tries OPFS for assets of at least 64 KiB and falls back to IndexedDB. Weights live in a separate checkpoint table keyed by run and epoch. Training uses a project snapshot and writes updates to the local run. A peer needs both the appropriate data and weights to run the same checkpoint. [Asset and checkpoint storage](../src/data/db.ts) · [Training sessions and checkpoint lookup](../src/ml/session.ts) · [OPFS behavior](https://developer.mozilla.org/en-US/docs/Web/API/File_System_API/Origin_private_file_system)
- Forge already distinguishes shareable settings from a full backup. A recipe carries the task, label definitions, model, graph, training settings, and augmentation. A backup also carries example files and checkpoint weights. Preserve these as deliberate actions. Give a collaborative recipe its own room ID and schema version, and allow each participant to copy a revision into a local project. [Recipe and backup formats](../src/data/bundle.ts)

## First prototype

Use a versioned Yjs document for a recipe and start by editing individual training settings and augmentation values. Seed it once from a validated recipe. Show the model and graph from the same snapshot. Keep structural changes such as replacing the model or changing graph edges outside the first editing scope. Forge already validates graph topology, and convergence alone cannot guarantee a valid training graph. [Recipe validation](../src/data/schema.ts) · [Graph validation](../src/ml/spec.ts) · [Yjs shared types](https://docs.yjs.dev/getting-started/working-with-shared-types)

| Action | Expected behavior |
| --- | --- |
| Edit independent fields | Apply changes to individual shared keys and preserve both edits after reconnect. |
| Concurrent edits to one field | Show the value selected by Yjs after synchronization and let the user reapply their value. Avoid presenting local wall-clock timestamps as the authority. |
| Undo | Track the current editor's transaction origin. Refresh the view on remote changes without adding them to local undo history. |
| Reload or reconnect | Restore Yjs updates from a separate room-specific IndexedDB store. Exchange state vectors to fetch missing updates. Use explicit user action to copy the synchronized recipe into a local project. |
| Train from a shared revision | Copy the validated settings to a local project and use the existing run snapshot. Leave the live room open for subsequent edits. |

Yjs supports replaying duplicate updates and applying updates out of delivery order. Its state vectors describe which updates a replica has seen. Its IndexedDB provider persists the document locally, and its awareness protocol keeps live presence outside the saved document. Share presence only inside an opened room, using a display label, color, and editor panel. [Yjs updates and state vectors](https://docs.yjs.dev/api/document-updates) · [Undo origins](https://docs.yjs.dev/api/undo-manager) · [Offline persistence](https://docs.yjs.dev/getting-started/allowing-offline-editing) · [Awareness](https://docs.yjs.dev/getting-started/adding-awareness)

## Transport and publishing

| Transport | Fit | Cost and limits |
| --- | --- | --- |
| BroadcastChannel | Exercise two open tabs with zero backend configuration. | Tabs must share the origin and storage partition. A tab opened late needs a local snapshot or a state-vector exchange. Channel names offer no access control against other code on that origin. [Broadcast Channel API](https://developer.mozilla.org/en-US/docs/Web/API/Broadcast_Channel_API) |
| Yjs over WebRTC | Trial a small peer room with a signaling endpoint. | Peers exchange offers and ICE candidates through signaling and some networks require TURN relay. Data channels encrypt peer traffic. A room password controls entry for that connector. Per-user roles, revocation, and recovery when every peer leaves require additional design. [y-webrtc](https://github.com/yjs/y-webrtc) · [WebRTC signaling](https://developer.mozilla.org/en-US/docs/Web/API/WebRTC_API/Signaling_and_video_calling) · [Data channels](https://www.rfc-editor.org/rfc/rfc8831) · [TURN](https://www.rfc-editor.org/rfc/rfc8656) |
| Authenticated WebSocket room | Trial invited editors and viewers across devices with a predictable reconnect path. | Operate a room service and durable storage. A Cloudflare Worker can route upgrades to a Durable Object per room. Hibernation keeps clients connected while memory is released, so store the room snapshot or update log durably. Automate deletion and retention with the first hosted pilot. [Yjs WebSocket connector](https://github.com/yjs/y-websocket) · [Cloudflare Durable Object WebSockets](https://developers.cloudflare.com/durable-objects/best-practices/websockets/) |

For a hosted pilot, validate room membership and the origin at connection time, then enforce write authorization for each update. Scope invites to a room, identity, role, and expiry. Test that removing a member closes active sessions and blocks reconnect. A removed member may retain what they already copied. Bind presence identity to the authenticated room member. A room identifier alone grants no access. Review a provider's cross-tab relay before using it with role enforcement because those messages can bypass the server connection. [Yjs WebSocket cross-tab behavior](https://github.com/yjs/y-websocket)

Treat room updates as untrusted input. Bound message size, update rate, field types, and retention. Start each room from a fresh recipe projection and send only the agreed fields. Project filenames, sample hashes, labels that reveal private categories, metrics, test inputs, media, weights, and integration tokens can expose private information. Review the projected recipe before opening a room. A hosted relay can read the shared recipe unless an additional end-to-end encryption design is implemented. Keep public demos, model publishing, and collaborator access as distinct actions with separate recipient choices.

Forge's Pages build uses a generated Content Security Policy with `connect-src 'self' http: https:`. Allow only the chosen `wss` endpoint for a hosted pilot and verify the production service-worker shell and browser connection. A separately hosted service can be evaluated alongside the open-source Pages demo. Commercial hosting needs a separate deployment because GitHub Pages restricts use for commercial SaaS. [Forge policy generation](../scripts/offline.mjs) · [CSP connect-src](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Content-Security-Policy/connect-src) · [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)

## Measured and pending

The current editor was exercised in two Chromium tabs in the same Playwright browser context, using the production build at `ef5c759`. Both tabs opened the same new project with 12 epochs and batch size 16. The first changed epochs to 17 and showed **Saved**. The second still displayed 12, changed batch size to 8, and showed **Saved**. Reloading the first tab showed 12 epochs and batch size 8. This reproduces a stale full-record overwrite through ordinary training settings controls.

Forge now checks the saved revision inside each browser write transaction and asks a stale editor to reload the saved copy. Cross-device recipe collaboration remains a separate integration.

The isolated Node.js 26.8.2 probe used Yjs 13.6.27 and two recipe fields. Both independent offline edits survived. Applying reordered and repeated deltas to a fresh replica before the initial snapshot yielded the same recipe. Origin-scoped undo reversed the local edit while retaining the other field. Separate concurrent writes to one key resulted in the same authored value on both replicas. This exercises merge semantics in memory. The browser baseline above used the existing editor. Yjs persistence, network transports, and app integration remain unverified.

To reproduce the probe, create a temporary working directory, run `npm install --no-audit --no-fund --ignore-scripts --save-exact yjs@13.6.27`, and run the following with `node --input-type=module`.

```js
import assert from 'node:assert/strict';
import * as Y from 'yjs';

const root = new Y.Doc();
root.getMap('recipe').set('epochs', 12);
root.getMap('recipe').set('batchSize', 16);
const base = Y.encodeStateAsUpdate(root);
const baseline = Y.encodeStateVector(root);
const replicas = [new Y.Doc(), new Y.Doc()];
const [left, right] = replicas;
const recipe = doc => doc.getMap('recipe');
for (const replica of replicas) Y.applyUpdate(replica, base);
const author = Symbol('this tab');
const undo = new Y.UndoManager(recipe(left), { trackedOrigins: new Set([author]) });
left.transact(() => recipe(left).set('epochs', 20), author);
recipe(right).set('batchSize', 8);
const [changeA, changeB] = replicas.map(doc => Y.encodeStateAsUpdate(doc, baseline));
for (const [index, delta] of [changeB, changeA].entries()) Y.applyUpdate(replicas[index], delta);
assert.deepEqual(recipe(left).toJSON(), { epochs: 20, batchSize: 8 });
assert.deepEqual(recipe(right).toJSON(), recipe(left).toJSON());

const joiner = new Y.Doc();
for (const update of [changeB, changeA, changeA, base]) Y.applyUpdate(joiner, update);
assert.deepEqual(recipe(joiner).toJSON(), recipe(left).toJSON());
console.log('Independent offline edits, late bootstrap and duplicate/out-of-order deltas converged.');

undo.undo();
Y.applyUpdate(right, Y.encodeStateAsUpdate(left, Y.encodeStateVector(right)));
assert.deepEqual(recipe(right).toJSON(), { epochs: 12, batchSize: 8 });
console.log('Origin-scoped undo reverted the local change and retained the peer edit.');

const vector = Y.encodeStateVector(left);
recipe(left).set('epochs', 30);
recipe(right).set('epochs', 40);
const collision = replicas.map(doc => Y.encodeStateAsUpdate(doc, vector));
Y.applyUpdate(left, collision[1]);
Y.applyUpdate(right, collision[0]);
assert.deepEqual(recipe(left).toJSON(), recipe(right).toJSON());
assert.ok([30, 40].includes(recipe(left).get('epochs')));
console.log('Same-key concurrent writes converged to one authored value.');
for (const doc of [root, ...replicas, joiner]) doc.destroy();
```

Before a cross-device pilot, run the following checks.

1. In two Chromium tabs, edit different recipe fields, close and reopen one tab, then repeat with the network disabled. Verify both values, no remote changes on the local undo stack, and zero external requests for the tab-only mode.
2. Repeat on WebKit and Firefox. Open a separate browser context to confirm that it stays isolated, then exercise a real hosted room on two devices and across different networks.
3. Verify duplicate delivery, late join, reload with offline edits, room-session expiry, a viewer attempting a write, and an editor whose access is revoked while connected. Check that an unvalidated room update cannot overwrite a local project.
4. Capture transport payloads and confirm the absence of local dataset and checkpoint information. Measure reconnect time and state size after repeated edits. Restore from storage after restarting the room service, then verify that an expired room and its persisted data are removed.

Cross-device latency, TURN reachability, browser persistence after eviction, room authorization, room deletion, and production deployment were outside the measured probe.
