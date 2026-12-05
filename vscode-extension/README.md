
# RepoTrace

RepoTrace is a **VS Code extension** that helps teams triage GitHub issues from a dedicated sidebar—no web app, no dummy data. It connects to your GitHub repo, analyzes an issue, predicts the skills it needs, points at matching code, ranks collaborators, and can assign someone with optional Slack notifications.

## What it does

| Step              | What RepoTrace does                                                                      |
| ----------------- | ---------------------------------------------------------------------------------------- |
| Connect           | Sign in with GitHub and link an `owner/repo` (from your workspace remote or settings). |
| Browse issues     | Load open issues for the connected repository.                                           |
| Analyze & Refine  | Run skill prediction, code matching, collaborator ranking, and a short recommendation.   |
| Assign            | Assign (or unassign) a collaborator on the real GitHub issue and leave a comment.        |
| Notify (optional) | Post Analyze / Assign updates to **your** Slack channel via an Incoming Webhook.   |

**Slack is optional.** Core triage (GitHub + Analyze + Assign) works without it. Each person or team configures their own webhook if they want notifications in their own Slack workspace.

## Quick start (Marketplace)

1. Install **RepoTrace** from the VS Code Marketplace (or a `.vsix`).
2. Open a folder that is a GitHub-linked git repo (or set `repotrace.githubRepo`).
3. Open the **RepoTrace** icon in the Activity Bar.
4. Click **Connect GitHub** and complete sign-in.
5. Select an issue → **Analyze & Refine** → review skills, code hits, and collaborators.
6. Click **Assign** on a collaborator when ready.
7. (Optional) Set up Slack so Analyze/Assign also notify your channel (see below).

You do **not** need to clone the RepoTrace monorepo or configure Python for normal use.

## Analyze engines

Analyze can run in two ways:

| Mode                      | When to use                                                                                                                                                   |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Cloud** (default) | `repotrace.apiUrl` points at a healthy API (hosted Analyze service). Best for Marketplace users.                                                            |
| **Local**           | One-click **Set up local Analyze** installs a managed Python runtime under the extension. Useful offline or for stronger workspace-local code matching. |

| Status in UI   | Meaning                                                                             |
| -------------- | ----------------------------------------------------------------------------------- |
| Cloud          | API is healthy; Analyze uses cloud.                                                 |
| Local ready    | Local runtime is installed (or power-user monorepo override).                       |
| Setup required | No cloud and local runtime not installed yet—click **Set up local Analyze**. |

Cloud API notes for operators: [`../services/analyze_api/README.md`](../services/analyze_api/README.md).

## Slack setup (optional, per person / team)

RepoTrace does **not** share one global Slack channel. Notifications go only to the Incoming Webhook URL each user (or team) pastes into VS Code. Everyone who wants Slack alerts creates a webhook for **their** workspace and channel.

### Why webhooks are personal

- A Slack Incoming Webhook is a **secret URL** that posts into one workspace and one channel. Whoever has the URL can send messages there.
- RepoTrace does not host a shared Slack bot or central notification service for all users. Each VS Code install only knows the webhook **you** configured in settings.
- Different people / companies use different Slack workspaces. A single RepoTrace webhook would either spam your channel with strangers’ triage events or leak your channel to everyone—so that model does not work.
- Personal (or team-owned) webhooks keep alerts private: your Analyze/Assign events go to **your** `#channel`, not to another user’s Slack.
- Teams that want a shared stream still can—create one webhook for a shared channel and give that URL only to teammates (via a secrets vault), not to the public.

### Create an Incoming Webhook

1. Open [Slack API: Incoming Webhooks](https://api.slack.com/messaging/webhooks) (or your workspace **Apps** directory).
2. Click **Create your Slack app** → **From scratch**.
3. Name it (e.g. `RepoTrace`) and pick the Slack workspace that should receive alerts.
4. In the app settings, open **Incoming Webhooks** and turn **Activate Incoming Webhooks** **On**.
5. Click **Add New Webhook to Workspace**.
6. Choose the channel (e.g. `#eng-triage` or `#all-repotrace`) and allow it.
7. Copy the webhook URL. It looks like:
   `https://hooks.slack.com/services/T.../B.../...`
8. Keep this URL private—anyone with it can post to that channel.

### Add the webhook in VS Code

1. Open **Settings** (`Ctrl+,` / `Cmd+,`) → search **RepoTrace**.
2. Set **RepoTrace: Slack Webhook Url** to the URL you copied
   **or** edit `settings.json`:

```json
"repotrace.slackWebhookUrl": "https://hooks.slack.com/services/T.../B.../...",
"repotrace.slackNotifyOnAnalyze": true
```

3. Reload the window if the extension was already open.
4. Run **Analyze & Refine** or **Assign**. You should get:
   - A message in your Slack channel from the RepoTrace app
   - A VS Code toast: **RepoTrace: Slack notification sent.**

### Team tip

- **Same channel for a team:** share the webhook only with teammates who should post there (prefer a shared secrets vault, not chat history).
- **Personal alerts:** each person creates their own webhook into a private channel or DM-style destination.
- **Skip Slack:** leave `repotrace.slackWebhookUrl` empty. Analyze and Assign still work; Slack is simply skipped.

Power users can also set `SLACK_WEBHOOK_URL` in a monorepo `RepoTrace/.env`; the UI setting is the normal path for Marketplace users.

## Settings reference

```json
"repotrace.apiUrl": "https://repotrace-production.up.railway.app",
"repotrace.preferCloud": true,
"repotrace.githubRepo": "owner/repo",
"repotrace.slackWebhookUrl": "https://hooks.slack.com/services/XXX/YYY/ZZZ",
"repotrace.slackNotifyOnAnalyze": true
```

| Setting                            | Purpose                                                                         |
| ---------------------------------- | ------------------------------------------------------------------------------- |
| `repotrace.apiUrl`               | Cloud Analyze API base URL.                                                     |
| `repotrace.preferCloud`          | Prefer cloud when the API is healthy.                                           |
| `repotrace.githubRepo`           | `owner/name` if auto-detect from `origin` is wrong/empty.                   |
| `repotrace.slackWebhookUrl`      | Your Slack Incoming Webhook URL.                                                |
| `repotrace.slackNotifyOnAnalyze` | Also notify Slack after Analyze (Assign always notifies when a webhook is set). |

Power-user overrides (optional; not needed for Marketplace use):

```json
"repotrace.pythonPath": "C:\\Users\\you\\Documents\\RepoTrace\\.venv\\Scripts\\python.exe",
"repotrace.repoRoot": "C:\\Users\\you\\Documents\\RepoTrace"
```

RepoTrace may also read `GITHUB_TOKEN` and `SLACK_WEBHOOK_URL` from `RepoTrace/.env` when developing against the monorepo.

## How the pieces fit (monorepo)

For contributors and operators:

- **`vscode-extension/`** — the product users install (sidebar UI + GitHub + Slack).
- **`AI_Orchestrator/`** (+ related Python modules) — skill classification, code intelligence, history, and routing used by Analyze.
- **`services/analyze_api/`** — FastAPI cloud wrapper so Marketplace installs can Analyze without a local Python setup.

## Build and package (developers)

```powershell
cd vscode-extension
npm install
npm run package
code --install-extension .\repotrace-0.5.5.vsix --force
```

`npm run package` bundles Python analysis modules into `python/` for one-click local Analyze setup.

## Notes

- Issues, collaborators, assign/unassign use the GitHub API with your signed-in account.
- Slack posts only to the webhook you configure—not to other users’ Slack workspaces.
- First-time **local** Analyze setup downloads ML dependencies and can take several minutes.
- Code-file matching is strongest when Analyze can see the opened workspace (local mode) or when the cloud API can clone the connected repo.
