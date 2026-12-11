import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import Stripe from 'stripe';
import { createMarketplace } from '../services/team/marketplace';
import { createTeamService } from '../services/team/service';
import { createProject } from '../src/domain';

test('marketplace splits payment, fulfills only signed orders, and revokes refunded purchases', async () => {
  const database = new DatabaseSync(':memory:');
  const origin = 'https://forge.example.test';
  const proxyKey = 'test-proxy-secret-not-used-for-deployment';
  const secret = 'whsec_market_fixture';
  const stripe = new Stripe('sk_test_market_fixture');
  const sample = createProject('Classification recipe', 'image-classification');
  const extension = {
    apiVersion: 1, id: 'creator.classifier', name: 'Classification pack', version: '1.0.0',
    description: 'A compact classification example', author: 'Fixture author', templates: [{ ...sample, version: 1 }],
  };
  const sku = extension.id + '@' + extension.version;
  const catalog = [{ price: 999, license: 'CC-BY-4.0', account: 'acct_creator', extension }];
  let orderId = '';
  let created = 0;
  const session = {
    object: 'checkout.session', status: 'open', mode: 'payment', id: 'cs_test_fixture', url: 'https://checkout.stripe.com/c/pay/fixture',
  } as Stripe.Response<Stripe.Checkout.Session>;
  stripe.checkout.sessions.create = async (params, options) => {
    created++;
    orderId = params!.client_reference_id!;
    assert.deepEqual(params!.payment_intent_data, { application_fee_amount: 199, transfer_data: { destination: 'acct_creator' } });
    assert.equal(params!.line_items![0].price_data!.unit_amount, 999);
    assert.equal(options!.idempotencyKey, 'forge-marketplace-' + orderId);
    return session;
  };
  stripe.checkout.sessions.retrieve = async () => session;
  const marketplace = createMarketplace({ database, origin, stripe, secret, live: false, catalog });
  const service = createTeamService({ database, origin, proxyKey, recipeLimit: 1, marketplace });

  async function call(path: string, subject = '', method = 'GET', value?: unknown) {
    return service(new Request(origin + '/api/team/marketplace/' + path, {
      method, body: value === undefined ? undefined : JSON.stringify(value),
      headers: { Origin: origin, 'X-Forge-Proxy-Key': proxyKey, 'X-Forge-Subject': subject, 'Content-Type': 'application/json' },
    }));
  }

  function event(type: string, object: object, valid = true) {
    const payload = JSON.stringify({ type, livemode: false, data: { object } });
    const signature = stripe.webhooks.generateTestHeaderString({ payload, secret: valid ? secret : 'whsec_other' });
    return service(new Request(origin + '/api/team/marketplace/stripe', {
      method: 'POST', body: payload, headers: { 'X-Forge-Proxy-Key': proxyKey, 'Stripe-Signature': signature },
    }));
  }

  try {
    const visible = await call('catalog');
    assert.equal(visible.status, 200);
    const [card] = await visible.json();
    assert.deepEqual(card, {
      sku, name: extension.name, author: extension.author, description: extension.description, version: extension.version, price: 999, license: 'CC-BY-4.0',
    });
    assert.equal((await call('checkout', '', 'POST', { sku })).status, 401);
    assert.equal((await call('manifest', 'buyer', 'POST', { sku })).status, 404);
    assert.deepEqual(await (await call('checkout', 'buyer', 'POST', { sku, price: 1 })).json(), { url: session.url });
    assert.deepEqual(await (await call('checkout', 'buyer', 'POST', { sku })).json(), { url: session.url });
    assert.equal(created, 1);

    const complete = {
      ...session, status: 'complete', metadata: { forge_order: orderId }, client_reference_id: orderId,
      payment_intent: 'pi_fixture', payment_status: 'paid', currency: 'usd', amount_total: 999,
    };
    assert.equal((await event('checkout.session.completed', complete, false)).status, 400);
    assert.equal((await event('checkout.session.completed', { ...complete, amount_total: 1 })).status, 200);
    assert.deepEqual(await (await call('library', 'buyer')).json(), []);
    assert.equal((await event('checkout.session.completed', complete)).status, 200);
    assert.equal((await event('checkout.session.completed', complete)).status, 200);
    assert.deepEqual(await (await call('library', 'buyer')).json(), [{ sku, name: extension.name, version: extension.version }]);
    assert.equal((await call('manifest', 'stranger', 'POST', { sku })).status, 404);
    const purchased = await call('manifest', 'buyer', 'POST', { sku });
    assert.equal((await purchased.json()).id, extension.id);
    assert.equal((await event('charge.refunded', { payment_intent: 'pi_fixture', refunded: true })).status, 200);
    assert.equal((await call('manifest', 'buyer', 'POST', { sku })).status, 404);
  } finally { database.close(); }
});
