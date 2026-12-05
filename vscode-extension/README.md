# RepoTrace

RepoTrace is a VS Code extension for investigating GitHub issues, opening matching code, recommending collaborators, and tracking assignment decisions from a dedicated sidebar.

## Normal use (Marketplace)

1. Install **RepoTrace** from the VS Code Marketplace (or a `.vsix`).
2. Open a GitHub-linked workspace folder.
3. Open the **RepoTrace** sidebar.
4. Click **Connect GitHub**.
5. Select an issue and use Assign / Slack as needed.
6. For **Analyze & Refine**:
   - If `repotrace.apiUrl` points to a healthy cloud API, Analyze uses cloud automatically.
   - Otherwise click **Set up local Analyze** once (creates a managed Python runtime), then Analyze.

You do **not** need to clone the RepoTrace monorepo or set `pythonPath` / `repoRoot` for normal use.

## Analyze engines

| Mode | When |
|---|---|
| Cloud | `repotrace.apiUrl` is set and `/health` succeeds |
| Local ready | One-click setup completed, or power-user monorepo override |
| Setup required | No cloud and local runtime not installed yet |

Cloud API docs: [`../services/analyze_api/README.md`](../services/analyze_api/README.md)

## Optional settings

```json
"repotrace.apiUrl": "https://repotrace-production.up.railway.app",
"repotrace.preferCloud": true,
"repotrace.slackWebhookUrl": "https://hooks.slack.com/services/XXX/YYY/ZZZ",
"repotrace.slackNotifyOnAnalyze": true,
"repotrace.githubRepo": "owner/repo"
```

Power-user overrides (optional):

```json
"repotrace.pythonPath": "C:\\Users\\you\\Documents\\RepoTrace\\.venv\\Scripts\\python.exe",
"repotrace.repoRoot": "C:\\Users\\you\\Documents\\RepoTrace"
```

RepoTrace also reads `GITHUB_TOKEN` and `SLACK_WEBHOOK_URL` from `RepoTrace/.env` when present.

## Build and package

```powershell
cd vscode-extension
npm install
npm run package
code --install-extension .\repotrace-0.5.3.vsix --force
```

`npm run package` bundles Python analysis modules into `python/` for one-click local setup.

## Notes

- Issues, collaborators, assign/unassign, and Slack work with GitHub only.
- Local Analyze first setup downloads ML dependencies and can take several minutes.
- Code-file matching is strongest when Analyze runs locally against the opened workspace.
