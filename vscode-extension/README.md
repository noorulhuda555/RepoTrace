# RepoTrace

RepoTrace is a VS Code extension for investigating GitHub issues, opening matching code, recommending collaborators, and tracking assignment decisions from a dedicated sidebar.

## What the extension does

RepoTrace provides these sections in the sidebar:
- `Active Issue`
- `Predicted Skills`
- `Code Intelligence`
- `Recommended Developers`
- `Historical Resolutions`
- `Activity Feed`

It can:
- load open issues from the detected GitHub repo
- load assignable collaborators/assignees (with fallbacks when needed)
- run the Python `AI_Orchestrator`
- open matching workspace files and highlight the target lines
- persist active issue, assignee, activity feed, and last analysis in workspace storage
- log assignment/unassignment and analysis events to the RepoTrace output channel and terminal

## Build and install

```powershell
cd vscode-extension
npm install
npm run compile
npm run package
code --install-extension .\repotrace-0.4.1.vsix --force
```

## Required settings

```json
"repotrace.pythonPath": "C:\\Users\\you\\Documents\\RepoTrace\\.venv\\Scripts\\python.exe",
"repotrace.repoRoot": "C:\\Users\\you\\Documents\\RepoTrace"
```

Optional:

```json
"repotrace.githubRepo": "owner/repo"
```

RepoTrace also reads `GITHUB_TOKEN` from `RepoTrace/.env`.

## Use it

1. Open the target repository as the VS Code workspace.
2. Open the **RepoTrace** sidebar.
3. Select an issue from **All issues**.
4. Click **Analyze & Refine**.
5. Click a code hit to open and highlight the matching lines.
6. Click **Assign** to assign one collaborator, or **✓ Assigned (Undo)** to revert.
7. Click a historical resolution to open a readable fix summary and diff.

## Notes

- The extension uses live GitHub data and module output only; no seeded sidebar answers are shipped.
- `vsce` still warns if there is no `LICENSE` file; local testing still works, but you should add one before publishing.
