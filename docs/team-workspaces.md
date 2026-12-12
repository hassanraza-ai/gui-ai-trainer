# Hosted team workspaces

Team workspaces share Forge recipes through an optional same-origin service. An owner creates a workspace, distributes one-time invites, and manages members and saved recipes. Editors can publish a project recipe. Viewers can open a saved copy in their local editor. Data examples, test cases, and checkpoint weights stay in the local workspace. The default GitHub Pages build runs without the team service.

Shared recipe settings refresh while the panel is open. The panel shows how many other members are active and which settings they are editing. Presence expires after 30 seconds and stays in service memory. Editors can change epochs, batch size, learning rate, and seed. Concurrent edits to separate fields survive. An edit that overlaps a newer value in the same field gets a conflict and the current value. Expand **Model architecture** to edit a shared layer stack. The service keeps concurrent edits to separate layers and detects conflicts when two members change the same layer or make overlapping changes to the order. Viewers can inspect the saved architecture. **Open copy** brings the saved model and settings into a local project.

Expand **Shared dataset review** to publish filenames, asset hashes, label assignments, and splits for up to 500 examples in a supported project. Editors can update labels and splits. Separate fields can be changed concurrently. Publishing again adds new examples and preserves reviews already saved.

To apply the review, open a project with matching local assets, then select **Apply to local project**. Forge matches examples by content hash and labels by name. Locked test splits and excluded examples stay unchanged. The review supports classification and regression datasets. Example files and checkpoint weights stay local.

## Hosting

Build Forge with Node.js 24 or newer and `VITE_FORGE_TEAMS=1 npm run build`. Serve `dist/` at the root of an HTTPS host with a reverse proxy. The hosted build expects the team API under `/api/team/` and the sign-in proxy under `/oauth2/`. Use a separate host for the commercial service. [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)

1. Register a confidential OIDC application with your identity provider. Set its redirect URI to `https://your-forge-host/oauth2/callback`. Use an organization issuer or domain restriction that identifies the intended accounts.
2. Copy the [OAuth2 Proxy example](../services/team/oauth2-proxy.cfg.example) outside the source tree. Fill in the issuer, client ID, redirect URI, and organization domain. Supply `OAUTH2_PROXY_CLIENT_SECRET` and `OAUTH2_PROXY_COOKIE_SECRET` from your host's secret store. Verify that `X-Auth-Request-User` contains the same stable subject across sign-ins for the chosen issuer before inviting users. [OAuth2 Proxy configuration](https://oauth2-proxy.github.io/oauth2-proxy/configuration/overview/) · [OIDC provider](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/providers/oidc.go)
3. Set `FORGE_TEAM_ORIGIN` to your exact HTTPS origin, with no trailing slash. Set `FORGE_TEAM_DATABASE` to a file on a persistent volume and `FORGE_TEAM_PROXY_KEY` to a random secret of at least 32 bytes. Start the API with `npm run teams`. It listens on loopback port 8787 by default.
4. Install the [Nginx location example](../services/team/nginx.conf.example) in the HTTPS server block. Set the static build directory and inject the same proxy secret as `FORGE_TEAM_PROXY_KEY`. The proxy obtains the subject from the authentication subrequest and replaces the incoming identity and shared-key headers. Keep the upstream ports private. [Nginx auth_request integration](https://oauth2-proxy.github.io/oauth2-proxy/configuration/integrations/nginx/)
5. Open Team workspaces and sign in. Verify that an owner can invite a separate viewer, and that the viewer can open a recipe and cannot publish it. Check sign-out and a denied request without a session before granting routine access.

The service uses SQLite and supports a single host with persistent storage. Back up that database. `FORGE_TEAM_RECIPE_LIMIT` sets the maximum number of recipes per workspace and defaults to 40. The API checks the quota inside the write transaction. An invite expires after 24 hours or after its first successful redemption. An owner can revoke an enrolled member or delete the workspace and its associated recipes and invites.

## Verification

`npm run test:teams` exercises the team API using a simulated authenticated proxy. It checks unauthenticated requests, membership roles, request-origin validation, one-time invites, recipe quotas, revocation, and deletion. The hosted-build Playwright test opens the team interface and verifies sharing and local restore through the same service. A production SSO round trip requires the deployed proxy and an identity provider registration.
