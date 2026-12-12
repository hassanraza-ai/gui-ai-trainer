import { z } from 'zod';
import { parseExtension } from './extension-manifest';

const envelope = z.strictObject({
  payload: z.string().min(1).max(64 * 1024), signature: z.string().regex(/^[A-Za-z0-9_-]{86}$/),
});
const payload = z.discriminatedUnion('type', [
  z.strictObject({ type: z.literal('forge-extension'), manifest: z.unknown() }),
  z.strictObject({
    type: z.literal('forge-revocations'), expires: z.iso.datetime(),
    revoked: z.array(z.string().regex(/^[a-z0-9.-]{3,80}@\d{1,4}\.\d{1,4}\.\d{1,4}$/)).max(1000),
  }),
]);
const jwk = z.object({
  kty: z.literal('EC'), crv: z.literal('P-256'),
  x: z.string().regex(/^[A-Za-z0-9_-]{43}$/), y: z.string().regex(/^[A-Za-z0-9_-]{43}$/),
});

export async function verifyExtensionEnvelope(input: unknown, trust: unknown) {
  const { signature, payload: encoded } = envelope.parse(input);
  const publicKey = await crypto.subtle.importKey('jwk', jwk.parse(trust), { name: 'ECDSA', namedCurve: 'P-256' }, false, ['verify']);
  const raw = Uint8Array.from(atob(signature.replaceAll('-', '+').replaceAll('_', '/')), char => char.charCodeAt(0));
  const signed = new TextEncoder().encode(encoded);
  if (!await crypto.subtle.verify({ name: 'ECDSA', hash: 'SHA-256' }, publicKey, raw, signed)) {
    throw new Error('The extension signature does not match the configured publisher.');
  }
  return payload.parse(JSON.parse(encoded));
}

export async function verifyExtensionRelease(input: unknown, trust: unknown, revoked: string[] = [], checkCompatibility = true) {
  const statement = await verifyExtensionEnvelope(input, trust);
  if (statement.type !== 'forge-extension') throw new Error('Choose a signed extension package.');
  const extension = parseExtension(statement.manifest, true, checkCompatibility);
  if (revoked.includes(`${extension.id}@${extension.version}`)) throw new Error('The publisher has withdrawn this extension version.');
  return extension;
}

export async function extensionRevocations(trust: unknown, endpoint: string) {
  const url = new URL(endpoint, location.href);
  if (url.origin !== location.origin) throw new Error('The publisher revocation list must be hosted with Forge.');
  url.searchParams.set('forge-revocations', String(Date.now()));
  const response = await fetch(url, { cache: 'no-store', credentials: 'omit', signal: AbortSignal.timeout(7000) });
  if (!response.ok || Number(response.headers.get('content-length')) > 96 * 1024) throw new Error('Could not read the publisher revocation list.');
  const text = await response.text();
  if (text.length > 96 * 1024) throw new Error('The publisher revocation list is too large.');
  const statement = await verifyExtensionEnvelope(JSON.parse(text), trust);
  if (statement.type !== 'forge-revocations' || Date.parse(statement.expires) <= Date.now()) throw new Error('The publisher revocation list is invalid or expired.');
  return statement.revoked;
}
