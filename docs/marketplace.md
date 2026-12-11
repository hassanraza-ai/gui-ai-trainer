# Hosted template marketplace

Visitors can browse published recipe packs before signing in. A buyer uses the organization-configured sign-in service to open Stripe Checkout and install completed purchases into Forge. The catalog comes from a server-side file maintained by the marketplace operator. Each listing carries its author, license, version, price, and a declarative Forge extension. The extension contains recipes and runs through the same validator as a local extension.

## Connect and publish

The marketplace runs on the same HTTPS host as the [team workspace service](team-workspaces.md). Enable it with `VITE_FORGE_MARKETPLACE=1` in the build and add the marketplace locations from the [Nginx example](../services/team/nginx.conf.example). The default GitHub Pages app continues to offer its free extension catalog.

1. Onboard creators who can receive transfers in your Stripe Connect account. Set `FORGE_MARKETPLACE_CATALOG` to a server-owned JSON file based on [the example](../services/team/catalog.example.json). Review each creator's manifest and license, assign a unique ID and version, and specify the connected account and price in USD cents.
2. Supply `FORGE_STRIPE_KEY` and `FORGE_STRIPE_WEBHOOK_SECRET` from the host's secret store. Use Stripe test mode first. Register a signed snapshot endpoint at `https://your-forge-host/api/team/marketplace/stripe` for `checkout.session.completed`, `checkout.session.expired`, `checkout.session.async_payment_succeeded`, `charge.refunded`, and `charge.dispute.created`. Use the platform account's events. [Stripe webhooks](https://docs.stripe.com/webhooks)
3. Complete a test purchase from a signed-in account. Confirm that the catalog does not expose a creator account ID or manifest, checkout shows the expected SKU price, Stripe receives the intended transfer and fee, and the manifest becomes available after the paid event. Configure your payment, payout, tax, refund, and dispute operations before enabling live payments. [Checkout fulfillment](https://docs.stripe.com/checkout/fulfillment.md?ui=full-page) · [Destination charges](https://docs.stripe.com/connect/destination-charges.md?platform=web&ui=stripe-hosted)

For each purchase Forge sets the platform fee to 20% of the listed price, rounded down to a cent. The connected creator account receives the balance before any provider fees or adjustments. Stripe deducts processing fees from the platform. The server uses the order's stored price, connected account, and manifest version. Paid events grant a single entitlement for the buyer and version. A full refund or new dispute revokes future downloads. A copy already installed on a device can remain there.

## Verification

`npm run test:teams` exercises server-controlled prices, the Connect payment request, signed and duplicate events, purchase isolation, and refunds with a Stripe fixture. The hosted-build browser test browses the public catalog and installs a purchased manifest. A deployed Connect test payment is a separate acceptance check.
