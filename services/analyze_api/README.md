# RepoTrace Analyze API

Cloud wrapper around `AI_Orchestrator` for Marketplace installs.

## Run locally

From the RepoTrace monorepo root (with the main `.venv` active):

```powershell
pip install -r services/analyze_api/requirements.txt
pip install -r requirements.txt
uvicorn services.analyze_api.main:app --host 0.0.0.0 --port 8080
```

Health check: `GET http://localhost:8080/health`  
Triage: `POST http://localhost:8080/v1/triage`

## Deploy on Railway (recommended)

Railpack often fails on this monorepo. Use the repo **Dockerfile** instead.

1. Push latest code (includes `Dockerfile`, `railway.toml`, `.dockerignore`).
2. In Railway → your service → **Settings**:
   - Builder: **Dockerfile** (repo already sets this in `railway.toml`)
   - Root directory: repo root (not a subfolder)
3. Optional env var:
   - `GITHUB_TOKEN` = GitHub token for history/routing
4. Start command (if Railway overrides it):
   `python -m services.analyze_api`
5. Redeploy.
6. Open `https://YOUR-RAILWAY-HOST/health`

If logs say `Could not import module "services.analyze_api.main"`, Railway is still using an old start command. Set start command to:
`python -m services.analyze_api`

Then set in VS Code:

```json
"repotrace.apiUrl": "https://your-deployed-host",
"repotrace.preferCloud": true
```

### If Railway still uses Railpack
In service settings, set:
- **Builder** = `Dockerfile`
- **Dockerfile path** = `Dockerfile`

Or delete the service and create a new one from the GitHub repo after pushing these files.

## Notes

- Code Intelligence that needs the user's local files works best with local Analyze.
- Cloud mode still returns skills / history / routing / explanation from issue text + GitHub APIs.
