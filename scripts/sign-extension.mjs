import { createPrivateKey, createPublicKey, sign } from 'node:crypto';
import { readFileSync } from 'node:fs';

const [action, keyFile, input] = process.argv.slice(2);
if (!keyFile || !['public-key', 'sign'].includes(action) || (action === 'sign' && !input)) {
  console.error('Usage: node scripts/sign-extension.mjs public-key key.pem | sign key.pem statement.json');
  process.exit(1);
}
const key = createPrivateKey(readFileSync(keyFile));
const publicKey = createPublicKey(key).export({ format: 'jwk' });
if (publicKey.kty !== 'EC' || publicKey.crv !== 'P-256') throw new Error('Choose a P-256 signing key.');
if (action === 'public-key') {
  process.stdout.write(JSON.stringify(publicKey) + '\n');
} else {
  const payload = readFileSync(input, 'utf8');
  JSON.parse(payload);
  const signature = sign('sha256', Buffer.from(payload), { key, dsaEncoding: 'ieee-p1363' }).toString('base64url');
  process.stdout.write(JSON.stringify({ payload, signature }, null, 2) + '\n');
}
