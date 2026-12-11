import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import type { DatabaseSync } from 'node:sqlite';
import Stripe from 'stripe';
import { z } from 'zod';
import { manifestLimit, parseExtension } from '../../src/data/extension-manifest';
import { body, json, readPayload, TeamError, type MarketplaceHandler } from './service';

const listing = z.strictObject({
  price: z.int().min(100).max(100_000),
  license: z.string().trim().min(1).max(100),
  account: z.string().regex(/^acct_[a-zA-Z0-9]+$/),
  extension: z.unknown(),
});
const checkoutInput = z.object({ sku: z.string().min(1).max(110) });
const fee = (amount: number) => Math.floor(amount / 5);
type Order = { id: string; price: number; account: string; extension: string; session: string | null };
type StripePayments = Pick<Stripe, 'checkout' | 'webhooks'>;

function offerings(raw: unknown) {
  const products = z.array(listing).max(100).parse(raw).map(({ extension: candidate, ...item }) => {
    const extension = parseExtension(candidate);
    if (Buffer.byteLength(JSON.stringify(extension)) > manifestLimit) throw new Error(`Marketplace extension ${extension.id} exceeds 64 KB.`);
    const { id, name, version, author, description } = extension;
    return { ...item, extension, sku: `${id}@${version}`, name, version, author, description };
  });
  if (new Set(products.map(item => item.sku)).size !== products.length) throw new Error('Marketplace products must have unique IDs and versions.');
  return products;
}

export function configuredMarketplace(database: DatabaseSync, origin: string) {
  const file = process.env.FORGE_MARKETPLACE_CATALOG;
  if (!file) return undefined;
  const apiKey = process.env.FORGE_STRIPE_KEY ?? '';
  const secret = process.env.FORGE_STRIPE_WEBHOOK_SECRET ?? '';
  if (!/^(?:sk|rk)_(?:test|live)_/.test(apiKey) || !secret.startsWith('whsec_')) throw new Error('Configure the Stripe server key and webhook secret.');
  const stripe = new Stripe(apiKey, { timeout: 12_000, maxNetworkRetries: 1 });
  return createMarketplace({ database, origin, stripe, secret, live: /^(?:sk|rk)_live_/.test(apiKey), catalog: JSON.parse(readFileSync(file, 'utf8')) });
}

export function createMarketplace({ database, origin, stripe, secret, live, catalog }: {
  database: DatabaseSync; origin: string; stripe: StripePayments; secret: string; live: boolean; catalog: unknown;
}): MarketplaceHandler {
  const products = offerings(catalog);
  database.exec(`
    CREATE TABLE IF NOT EXISTS market_orders (
      id TEXT PRIMARY KEY, subject TEXT NOT NULL, sku TEXT NOT NULL, price INTEGER NOT NULL,
      account TEXT NOT NULL, extension TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('pending','paid','expired','revoked')),
      session TEXT UNIQUE, intent TEXT UNIQUE
    );
    CREATE UNIQUE INDEX IF NOT EXISTS market_active ON market_orders(subject, sku) WHERE status IN ('pending','paid');
    CREATE TABLE IF NOT EXISTS market_revoked (intent TEXT PRIMARY KEY);
  `);

  async function checkout(subject: string, sku: string) {
    const product = products.find(item => item.sku === sku);
    if (!product) throw new TeamError(404, 'This marketplace listing is unavailable.');
    const sold = database.prepare("SELECT id FROM market_orders WHERE subject = ? AND sku = ? AND status = 'paid'").get(subject, sku);
    if (sold) return json({ owned: true });

    database.prepare("INSERT OR IGNORE INTO market_orders (id,subject,sku,price,account,extension,status) VALUES (?,?,?,?,?,?,'pending')")
      .run(randomUUID(), subject, sku, product.price, product.account, JSON.stringify(product.extension));
    const order = database.prepare("SELECT id, price, account, extension, session FROM market_orders WHERE subject = ? AND sku = ? AND status = 'pending'")
      .get(subject, sku) as Order | undefined;
    if (!order) return json({ owned: true });

    let session: Stripe.Checkout.Session;
    if (order.session) {
      session = await stripe.checkout.sessions.retrieve(order.session);
      if (session.status === 'expired') {
        database.prepare("UPDATE market_orders SET status = 'expired' WHERE id = ? AND status = 'pending'").run(order.id);
        return json({ retry: true });
      }
    } else {
      const { name, version } = parseExtension(JSON.parse(order.extension));
      session = await stripe.checkout.sessions.create({
        mode: 'payment', allowed_payment_method_types: ['card'], adaptive_pricing: { enabled: false }, client_reference_id: order.id,
        success_url: origin + '/?marketplace=1', cancel_url: origin + '/?marketplace=1',
        line_items: [{ quantity: 1, price_data: {
          currency: 'usd', unit_amount: order.price, product_data: { name: `${name} ${version}` },
        } }],
        metadata: { forge_order: order.id },
        payment_intent_data: { transfer_data: { destination: order.account }, application_fee_amount: fee(order.price) },
      }, { idempotencyKey: 'forge-marketplace-' + order.id });
      database.prepare('UPDATE market_orders SET session = ? WHERE id = ? AND session IS NULL').run(session.id, order.id);
    }
    if (session.status === 'complete') return json({ processing: true });
    if (!session.url || new URL(session.url).origin !== 'https://checkout.stripe.com') throw new TeamError(502, 'Checkout is currently unavailable.');
    return json({ url: session.url });
  }

  function applyStripeEvent(event: Stripe.Event) {
    switch (event.type) {
      case 'checkout.session.completed':
      case 'checkout.session.async_payment_succeeded':
      case 'checkout.session.expired': {
        const session = event.data.object;
        const orderId = session.metadata?.forge_order;
        if (!orderId || session.client_reference_id !== orderId) return;
        const order = database.prepare("SELECT id, price, session FROM market_orders WHERE id = ? AND status = 'pending'").get(orderId);
        if (!order || (order.session && order.session !== session.id)) return;
        if (event.type === 'checkout.session.expired') {
          database.prepare("UPDATE market_orders SET status = 'expired', session = ? WHERE id = ? AND status = 'pending'").run(session.id, orderId);
          return;
        }
        if (session.payment_status !== 'paid' || session.currency !== 'usd' || session.amount_total !== order.price ||
            session.mode !== 'payment' || typeof session.payment_intent !== 'string') return;
        const revoked = database.prepare('SELECT 1 FROM market_revoked WHERE intent = ?').get(session.payment_intent);
        database.prepare("UPDATE market_orders SET status = ?, session = ?, intent = ? WHERE id = ? AND status = 'pending'")
          .run(revoked ? 'revoked' : 'paid', session.id, session.payment_intent, orderId);
        return;
      }
      case 'charge.refunded':
      case 'charge.dispute.created': {
        const charge = event.data.object;
        if (event.type === 'charge.refunded' && !(charge as Stripe.Charge).refunded) return;
        if (typeof charge.payment_intent !== 'string') return;
        database.prepare('INSERT OR IGNORE INTO market_revoked VALUES (?)').run(charge.payment_intent);
        database.prepare("UPDATE market_orders SET status = 'revoked' WHERE intent = ?").run(charge.payment_intent);
      }
    }
  }

  return async (request, path, subject) => {
    if (path === 'catalog' && request.method === 'GET') {
      return json(products.map(({ sku, name, description, author, version, price, license }) => ({ sku, name, description, author, version, price, license })));
    }
    if (path === 'library' && request.method === 'GET') {
      const purchases = database.prepare("SELECT sku, extension FROM market_orders WHERE subject = ? AND status = 'paid'").all(subject);
      return json(purchases.map(item => {
        const { name, version } = parseExtension(JSON.parse(String(item.extension)));
        return { sku: item.sku, name, version };
      }));
    }
    if (path === 'manifest' && request.method === 'POST') {
      const { sku } = checkoutInput.parse(await body(request));
      const purchase = database.prepare("SELECT extension FROM market_orders WHERE subject = ? AND sku = ? AND status = 'paid'").get(subject, sku);
      if (!purchase) throw new TeamError(404, 'This account has no purchase for the requested template.');
      return json(JSON.parse(String(purchase.extension)));
    }
    if (path === 'checkout' && request.method === 'POST') {
      const { sku } = checkoutInput.parse(await body(request));
      return checkout(subject, sku);
    }
    if (path === 'stripe' && request.method === 'POST') {
      const raw = await readPayload(request, 256 * 1024);
      let event: Stripe.Event;
      try {
        event = stripe.webhooks.constructEvent(raw, request.headers.get('stripe-signature') ?? '', secret);
      } catch { throw new TeamError(400, 'The Stripe webhook signature is invalid.'); }
      if (event.livemode !== live) throw new TeamError(400, 'The Stripe event mode does not match.');
      applyStripeEvent(event);
      return json({ received: true });
    }
    throw new TeamError(404, 'Marketplace resource not found.');
  };
}
