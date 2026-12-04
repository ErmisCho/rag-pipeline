# Interview day checklist

## A. Before the interview (about 30 min ahead)

1. **Resume the capacity**
   - Azure portal (account John Wicky) → **Resource groups** → `gist-rg` → `gistcapfr`.
   - Click **Resume**. Wait until **Status** shows **Active** (about 1 min). Click **Refresh** to update.
2. **Prove the demo works**
   - Fabric (app.fabric.microsoft.com) → workspace `gist-platform` → open `gist_daily` → **Run**.
   - Wait until the run shows **Succeeded** (several minutes).
   - If it fails: open the failed activity, copy the error message, paste it to Claude.
3. **Leave the capacity running** through the interview.
4. Read `docs/demo-script.md` once out loud.

## B. After the interview

1. Azure portal → `gistcapfr` → **Pause** → **Yes**. Status goes Pausing, then **Paused**.

Why: the F2 capacity costs about €0.36/h while active. Paused costs nothing for compute.

## C. If asked about OIDC (not live-tested yet)

Say: "Deploys sign in as a service principal with Contributor rights on the workspace only. OIDC is
configured: the federated credential exists in Entra and the script uses it when no secret is set.
The client secret is the current fallback; switching it off is the next step."

## D. Later: live OIDC test (postponed)

1. Resume the capacity (A.1).
2. GitHub → `ErmisCho/rag-pipeline` → **Settings** → **Secrets and variables** → **Actions** →
   delete `FABRIC_CLIENT_SECRET`. Without it, the deploy must use OIDC.
3. In `data_platform/pyproject.toml` change `version = "0.1.2"` to `"0.1.3"`. A new version forces a
   real upload and publish, so the publish-wait code runs for real. Commit and push to `main`
   (or a PR, merged after CI is green).
4. GitHub → **Actions** → the new run → job **deploy** → step **Deploy Fabric libraries**.
   Expect `Uploading ...0.1.3...` and then `Publish succeeded.` (about 10 min).
5. If it fails with `AADSTS70021` (no matching federated identity), OIDC is misconfigured. Restore
   the secret: Entra admin center → **App registrations** → `gist-deploy` → **Certificates &
   secrets** → **New client secret** → copy the value into a new GitHub secret
   `FABRIC_CLIENT_SECRET`. Then re-run the workflow.
6. If it succeeds: delete the old client secret in Entra (same page, bin icon). Now no long-lived
   secret exists anywhere.
7. Pause the capacity (B.1).
