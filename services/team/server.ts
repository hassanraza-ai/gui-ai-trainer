import { createServer } from 'node:http';
import { Readable } from 'node:stream';
import { DatabaseSync } from 'node:sqlite';
import { createTeamService } from './service';
import { configuredMarketplace } from './marketplace';

const origin = process.env.FORGE_TEAM_ORIGIN ?? '';
const database = new DatabaseSync(process.env.FORGE_TEAM_DATABASE ?? 'forge-team.sqlite');
const handle = createTeamService({
  database, origin, marketplace: configuredMarketplace(database, origin), proxyKey: process.env.FORGE_TEAM_PROXY_KEY ?? '',
  recipeLimit: Number(process.env.FORGE_TEAM_RECIPE_LIMIT ?? 40),
});
const port = Number(process.env.FORGE_TEAM_PORT ?? 8787);
const server = createServer({ requestTimeout: 20_000, headersTimeout: 10_000 }, async (incoming, outgoing) => {
  if (!incoming.url?.startsWith('/api/team/') || !incoming.method) {
    outgoing.writeHead(404).end();
    return;
  }
  try {
    const method = incoming.method;
    const request = new Request(origin + incoming.url, {
      method, headers: new Headers(incoming.headers as Record<string, string>),
      ...(method !== 'GET' && method !== 'HEAD' ? { body: Readable.toWeb(incoming) as ReadableStream, duplex: 'half' } : {}),
    });
    const response = await handle(request);
    outgoing.writeHead(response.status, Object.fromEntries(response.headers));
    outgoing.end(response.body ? Buffer.from(await response.arrayBuffer()) : undefined);
  } catch {
    outgoing.writeHead(400).end();
  }
});
server.listen(port, '127.0.0.1', () => console.log(`Forge team API listening on loopback port ${port}`));
