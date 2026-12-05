# How RepoTrace Works

This document explains the whole RepoTrace project in plain language: what each module does, how the VS Code extension was built, how Slack fits in, and **why** the design looks the way it does.

If you only want end-user steps (install, webhook, settings), see [`vscode-extension/README.md`](vscode-extension/README.md).

---

## 1. What RepoTrace is

RepoTrace helps a developer (or team) **triage a real GitHub issue inside VS Code**:

1. Sign in to GitHub and connect a repository.
2. Pick an open issue.
3. Run **Analyze & Refine**.
4. See predicted **skills**, matching **code**, similar **past work**, and ranked **collaborators**.
5. **Assign** someone on GitHub (real API call + comment).
6. Optionally post a short update to **Slack**.

There is no separate web dashboard and no fake demo data in the product path. The sidebar talks to GitHub and to an Analyze pipeline (cloud or local).

---

## 2. Big picture (how the pieces fit)

```
┌─────────────────────────────────────────────────────────────┐
│                     VS Code Extension                         │
│  Sidebar UI  →  GitHub Auth / Issues / Assign                 │
│              →  Analyze (cloud OR local Python)               │
│              →  Slack Incoming Webhook (optional)             │
└───────────────┬───────────────────────────┬───────────────────┘
                │                           │
                ▼                           ▼
     Cloud Analyze API              Local AI_Orchestrator
     (services/analyze_api)         (bundled python/ modules)
                │                           │
                └───────────┬───────────────┘
                            ▼
              Same triage pipeline (6 steps)
```

**Design choice:** Keep “product surface” in VS Code only. Heavy ML stays in Python modules that the orchestrator calls in a fixed order. The extension does not re-implement ML in TypeScript.

---

## 3. End-to-end flow (easy steps)

### For a normal user

1. Install RepoTrace from the Marketplace (or a `.vsix`).
2. Open a GitHub-linked project folder in VS Code.
3. Open the **RepoTrace** Activity Bar icon.
4. Click **Connect GitHub** and finish the browser sign-in.
5. Confirm the connected repo (`owner/name`).
6. Select an issue in the list.
7. Click **Analyze & Refine**.
8. Read skills, code hits, history, and collaborator rankings.
9. Click **Assign** on a person (GitHub assignee + comment).
10. (Optional) Configure Slack so Analyze/Assign also notify a channel.

### What happens under the hood on Analyze

1. Extension gathers issue title/body, repo id, and token.
2. **Backend resolver** prefers cloud if `repotrace.apiUrl` is healthy; otherwise uses local Python.
3. Orchestrator runs: understand → skills → code → history → routing → explain.
4. Extension maps the JSON into the sidebar (and may refine code hits with a local workspace scout).
5. If Slack is configured and Analyze notify is on, a webhook message is posted and a VS Code toast confirms it.

### What happens under the hood on Assign

1. Extension calls GitHub’s assignees API for that issue.
2. It posts a short comment explaining the assignment.
3. It updates local “assigned by issue” state so the UI stays correct per issue.
4. If a Slack webhook is set, it posts an assignment message and shows a toast.

---

## 4. Python modules (each one, how it was done, why)

The Analyze brain lives as separate folders at the repo root. They can be run alone for research/CLI work, or together through `AI_Orchestrator`.

### 4.1 `AI_Orchestrator` — traffic controller

**Job:** Run the triage steps in a stable order and return one JSON result. It does **not** invent its own ML logic; it delegates.

**Pipeline steps:**

| Step id | Name | Module used |
|---|---|---|
| `understand` | Understand issue | Lightweight heuristics inside the orchestrator |
| `skills` | Predict skills | `Skill_classification` |
| `code` | Locate code | `CodeIntelligence` |
| `history` | Search historical knowledge | `Historical_Knowledge` |
| `routing` | Recommend developer | `Issue_Routing` |
| `explain` | Recommendation & explanation | `AI_Recommendation` |

**How it was done:**

- `RepoTraceOrchestrator.run(...)` marks each step pending → running → ok/error/skipped.
- Progress can emit **NDJSON on stderr** so the extension can show live step status.
- Final payload prints as JSON on stdout (`python -m AI_Orchestrator triage ...`).
- Failures in one step are recorded in `errors` so later steps can still try (partial results beat total failure).

**Design choices:**

- **Orchestrator, not a monolith:** teams could improve skills or routing without rewriting the UI.
- **Skip-heavy by default:** NLI rerankers are optional (`--full-models`) so Analyze stays usable on CPU and in cloud time budgets.
- **CLI contract for the extension:** stderr progress + stdout JSON is easy to spawn from Node without a custom RPC protocol.

---

### 4.2 `AI_issue_understanding`

**Job:** Understand what an issue is “about” using local pretrained Hugging Face models (bi-encoder retrieve + optional NLI rerank).

**How it was done:**

- Label space of skills/domains.
- Bi-encoder retrieves candidate labels.
- Optional DeBERTa zero-shot NLI reranks by entailment.
- Returns issue type + label predictions.

**Design choices:**

- **No training / no external LLM API** for this path: predictable cost, works offline, no prompt-injection surface to a third-party chat API.
- Kept as a research-capable module; the **orchestrator’s live “understand” step** currently uses a **fast heuristic** (keyword issue-type) so the default product path stays snappy. Skills still get the heavier zero-shot classifier.

---

### 4.3 `Skill_classification`

**Job:** Predict which skills an issue needs (e.g. Performance & Profiling, language hints) with scores for the UI.

**How it was done:**

- Taxonomy JSON of skill labels (language-agnostic domains + language labels).
- Zero-shot: embed issue text, rank skills, optional NLI rerank.
- Keyword language hints boost language detection without training.
- Packaged model artifacts can ship with the extension for local use.

**Design choices:**

- **Zero-shot over fine-tuning:** works across repos and languages without collecting labeled training sets per customer.
- **Scores as percents in the UI:** developers need a ranked shortlist, not raw cosine values.
- Orchestrator strips bulky candidate dumps before sending JSON to the extension to keep payloads small.

---

### 4.4 `CodeIntelligence`

**Job:** Find files / symbols most relevant to the issue (bug localization style ranking).

**How it was done:** Hybrid engine combining several signals:

- Token / BM25 lexical retrieval
- Semantic vectors
- Stack-trace mining when present
- Git history mining
- Dependency / code graph cues
- Ensemble ranker (`HybridCodeIntelligenceEngine`) merges them

**Design choices:**

- **Hybrid beats one model:** issues mention paths, APIs, or stack frames inconsistently; ensembles are more robust.
- Needs a **real workspace path** (local folder or a temporary clone in cloud).
- Cloud must **never** index the RepoTrace service source tree as a fallback—that produced false “hits” on RepoTrace’s own files. Cloud clones the **connected GitHub repo** instead.

---

### 4.5 `Historical_Knowledge`

**Job:** RAG over past issues/PRs for the same GitHub repo—“what did we do last time something similar happened?”

**How it was done:**

- `index`: mine GitHub items, embed documents, cache under `.repotrace_rag` (per repo).
- `search`: cosine retrieval, mapped to a stable 0–100 similarity for the UI.
- Optional auto-index when configured; otherwise requires a prior index run.

**Design choices:**

- **Cache on disk:** indexing is expensive; search should be fast after first build.
- **Per-repo caches:** history from repo A must not leak into repo B’s recommendations.
- Optional by default so Analyze does not surprise-hit GitHub rate limits.

---

### 4.6 `Issue_Routing`

**Job:** Rank who should get the issue (collaborators / past contributors).

**How it was done:**

- Mine PR/commit history from GitHub.
- Feature encodings of issue text + developer profiles.
- **LinUCB contextual bandit** store (`.repotrace_routing`) for learnable routing.
- Can blend a prior from Historical_Knowledge authors when that cache exists.
- Supports train / recommend / feedback style CLI flows.

**Design choices:**

- **Bandit over a static score:** assignment quality can improve with feedback over time.
- **Needs `owner/repo`:** without GitHub identity, there is no developer history to learn from.
- Training is opt-in (`auto_train_routing`) because mining PRs is slow and token-sensitive.

---

### 4.7 `AI_Recommendation`

**Job:** Turn all step JSON into one readable recommendation: headline, priority, explanation, action items, highlights.

**How it was done:**

- `RecommendationComposer` adapts skills/code/history/routing payloads (even when shapes differ slightly).
- Deterministic explanation builders (no required LLM call).
- Produces structured fields the sidebar can render safely.

**Design choices:**

- **Template/composition over generative chat:** explanations stay grounded in pipeline numbers; fewer hallucinations.
- Acts as the “product language” layer so each ML module can keep research-oriented schemas.

---

## 5. Cloud Analyze API (`services/analyze_api`)

**Job:** Let Marketplace users run the same orchestrator **without** cloning this monorepo or installing Python by hand.

**How it was done:**

- FastAPI app with `GET /health` and `POST /v1/triage`.
- Wraps `RepoTraceOrchestrator`.
- If the client’s local `workspace` path does not exist on the server (normal for cloud), it **shallow-clones** `owner/repo` into a temp directory, analyzes, then cleans up.
- Deployed with a **Dockerfile** (Railpack struggled with this monorepo layout).

**Design choices:**

- **Same code path as local:** one orchestrator, two runtimes → fewer “works on my machine” gaps.
- **Clone connected repo only:** avoids false code intel against RepoTrace’s own tree.
- Health check lets the extension decide cloud vs local automatically.

---

## 6. How the VS Code extension was made

Location: `vscode-extension/`.

### 6.1 Shape of the extension

| Piece | Role |
|---|---|
| `package.json` | Commands, Activity Bar view, settings, Marketplace metadata |
| `src/extension.ts` | Activation, message handling, Analyze/Assign/Slack orchestration |
| `src/providers/repoTraceView.ts` | Webview sidebar host |
| `media/main.js` + `styles.css` | Sidebar UI (issues, skills, code, collaborators, actions) |
| `src/api/*` | Analyze clients + backend resolver |
| `src/services/*` | GitHub auth, workspace, Slack, product state, local bootstrap, code scout |
| `python/` | Bundled copies of Python modules for one-click local Analyze |
| `scripts/bundle-python.js` | Copies modules into `python/` at package time |

**Design choice — webview sidebar, not a custom editor tab:** triage is a persistent side panel next to code. Retain context when hidden so selections survive panel switches.

### 6.2 Auth and GitHub data

- Prefer **VS Code GitHub auth session** (“Sign in with GitHub”).
- Secrets store can hold a token; settings/`GITHUB_TOKEN` are fallbacks for power users.
- Issues, collaborators, assign, unassign, and comments go through the **GitHub REST API** with the user’s permissions.
- Sign-out clears sensitive session state and issue lists so the UI cannot show another account’s data by mistake.

**Design choice:** Real GitHub actions only. No simulated assignees.

### 6.3 Product state in the UI

- Issues show gated placeholders until **Analyze** runs for that issue (avoids “0% match” noise).
- Per-issue assignment map in extension storage (assignment for #2 must not stick onto #5).
- Activity feed records recent Analyze/Assign events for the sidebar.

### 6.4 Hybrid Analyze (cloud + local)

```
BackendResolver
  ├─ preferCloud + apiUrl healthy? → CloudTriageClient (HTTP /v1/triage)
  ├─ else local runtime ready?     → LocalTriageClient (spawn python -m AI_Orchestrator)
  └─ else                          → prompt “Set up local Analyze” or error
```

**Local bootstrap (`runtimeBootstrap.ts`):**

1. Creates a managed venv under the extension’s `globalStorage`.
2. Installs requirements.
3. Syncs/uses bundled `python/` modules.
4. Writes `ready.json` so later Analyze calls are fast.

**Design choices:**

- Marketplace users should not need the monorepo.
- Cloud first for convenience; local fallback for offline / stronger workspace-local matching.
- One-click setup beats asking users to configure `pythonPath` / `repoRoot` (those remain power-user overrides).

### 6.5 Local code scout

After cloud Analyze, the extension can **scout the opened workspace** and sanitize explanations so file paths refer to the user’s project, not server temp clones or RepoTrace internals.

**Design choice:** Cloud is great for skills/routing; the open workspace is the ground truth for “open this file.”

### 6.6 Packaging and publish

- `npm run package` → `vsce package` → `.vsix`.
- Prepublish bundles Python modules.
- GitHub Actions can publish with Trusted Publishing (`vsce --oidc`) using an explicit package path so Marketplace updates do not stick on old versions.

---

## 7. Slack integration

### 7.1 What it is

Optional notifications using a **Slack Incoming Webhook**.

- On **Assign** (when a webhook is configured): posts who was assigned to which issue.
- On **Analyze** (when `repotrace.slackNotifyOnAnalyze` is true): posts that an issue was analyzed (e.g. top skill).
- On success: VS Code shows **“RepoTrace: Slack notification sent.”**
- On failure: error toast + Output channel log.
- If no webhook: Slack is skipped silently for the product path (core triage still works).

Implementation: `SlackService` posts `{ "text": "..." }` to the webhook URL from settings (or monorepo `.env` `SLACK_WEBHOOK_URL` for developers).

### 7.2 Why webhooks are personal / per-team

- A webhook URL is a **secret** that posts into **one** Slack workspace and channel.
- RepoTrace does not run a multi-tenant Slack app that fans out to every customer.
- Different users belong to different Slacks; a global webhook would either spam your channel or expose it.
- Each person or team creates a webhook for **their** channel and pastes it into **their** VS Code settings.
- Teammates who want a shared stream share one team webhook privately (secrets vault), not in public docs.

### 7.3 How to set Slack up (steps)

1. Create a Slack app → enable **Incoming Webhooks**.
2. Add a webhook to the channel you want (e.g. `#eng-triage`).
3. Copy the `https://hooks.slack.com/services/...` URL.
4. In VS Code Settings → RepoTrace → **Slack Webhook Url**, paste it.
5. Optionally enable **Slack Notify On Analyze**.
6. Analyze or Assign → check Slack + the VS Code toast.

Full wording also lives in [`vscode-extension/README.md`](vscode-extension/README.md).

### 7.4 Design choices for Slack

- **Incoming Webhooks over a full Slack Bolt bot:** zero server to host for messaging; one setting; enough for triage alerts.
- **Optional:** many users only need GitHub assign comments.
- **Toast on send:** earlier silent failures made webhook misconfig hard to notice; the toast closes that loop.
- **No “Test Slack” button in the final product:** real Analyze/Assign events are the verification path (less UI clutter).

---

## 8. Repository layout (quick map)

```
RepoTrace/
├── AI_Orchestrator/          # Triage traffic controller
├── AI_issue_understanding/   # Deeper issue understanding (HF models)
├── Skill_classification/     # Zero-shot skill prediction
├── CodeIntelligence/         # Hybrid code localization
├── Historical_Knowledge/     # RAG over past issues/PRs
├── Issue_Routing/            # LinUCB collaborator ranking
├── AI_Recommendation/        # Final explanation composer
├── services/analyze_api/     # Cloud FastAPI wrapper
├── vscode-extension/         # The product users install
├── Dockerfile / railway.toml # Cloud deploy hints
├── HOW_REPOTRACE_WORKS.md    # This document
└── vscode-extension/README.md# User-facing install / Slack / settings
```

---

## 9. Design principles (summary)

1. **VS Code is the product** — not a website with a plugin bolted on.
2. **Real GitHub** — issues, assignees, comments are live API calls.
3. **Modular ML** — each Python package owns one concern; orchestrator sequences them.
4. **Hybrid runtime** — cloud for convenience, local for workspace fidelity and fallback.
5. **Partial success** — one broken step should not erase useful signals from others.
6. **Optional Slack** — personal/team webhooks; never a shared global channel for all installs.
7. **Honest UX** — gate rankings until Analyze; toast when Slack fires; don’t index the wrong tree for code hits.

---

## 10. Developer quick commands

```powershell
# Extension
cd vscode-extension
npm install
npm run compile
npm run package

# Local orchestrator (from monorepo root, venv active)
python -m AI_Orchestrator triage --title "..." --body "..." --workspace "C:\path\to\repo" --repo owner/name

# Cloud API locally
uvicorn services.analyze_api.main:app --host 0.0.0.0 --port 8080
```

---

## 11. Related docs

| Doc | Audience |
|---|---|
| [`vscode-extension/README.md`](vscode-extension/README.md) | End users: install, settings, Slack webhook how-to |
| [`services/analyze_api/README.md`](services/analyze_api/README.md) | Operators: run/deploy cloud Analyze |
| This file | Contributors / reviewers: modules, extension, Slack, design rationale |
