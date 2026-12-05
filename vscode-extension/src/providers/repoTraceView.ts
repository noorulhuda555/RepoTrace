import * as vscode from 'vscode'
import type { GithubUser } from '../services/githubAuth'
import type { ProductViewState } from '../services/productState'
import type { AnalyzeBackendStatus } from '../services/runtimeBootstrap'

export type PanelState = {
  user?: GithubUser
  repo?: string
  workspace?: string
  product?: ProductViewState
  analyzeBackend?: AnalyzeBackendStatus
}

export class RepoTraceViewProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = 'repotrace.panel'

  private view?: vscode.WebviewView
  private state: PanelState = {}
  private messageHandler?: (msg: Record<string, unknown>) => void

  constructor(private readonly extensionUri: vscode.Uri) {}

  onMessage(handler: (msg: Record<string, unknown>) => void): void {
    this.messageHandler = handler
  }

  resolveWebviewView(
    webviewView: vscode.WebviewView,
    _context: vscode.WebviewViewResolveContext,
    _token: vscode.CancellationToken,
  ): void {
    this.view = webviewView
    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [vscode.Uri.joinPath(this.extensionUri, 'media')],
    }
    webviewView.webview.html = this.getHtml(webviewView.webview)
    webviewView.webview.onDidReceiveMessage((msg) => {
      if (this.messageHandler && msg && typeof msg === 'object') {
        this.messageHandler(msg as Record<string, unknown>)
      }
    })
    this.pushState()
  }

  setState(partial: PanelState): void {
    this.state = { ...this.state, ...partial }
    this.pushState()
  }

  pushState(): void {
    this.view?.webview.postMessage({ type: 'state', payload: this.state })
  }

  postProgress(ev: unknown): void {
    this.view?.webview.postMessage({ type: 'progress', payload: ev })
  }

  postError(message: string): void {
    this.view?.webview.postMessage({ type: 'error', payload: { message } })
  }

  postStatus(message: string): void {
    this.view?.webview.postMessage({ type: 'status', payload: { message } })
  }

  postPrefill(data: { title?: string; body?: string }): void {
    this.view?.webview.postMessage({ type: 'prefill', payload: data })
  }

  private getHtml(webview: vscode.Webview): string {
    const styleUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this.extensionUri, 'media', 'styles.css'),
    )
    const scriptUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this.extensionUri, 'media', 'main.js'),
    )
    const logoUri = webview.asWebviewUri(
      vscode.Uri.joinPath(this.extensionUri, 'media', 'logo.png'),
    )
    const nonce = getNonce()

    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta http-equiv="Content-Security-Policy"
        content="default-src 'none'; img-src ${webview.cspSource} https: data:; style-src ${webview.cspSource}; script-src 'nonce-${nonce}';" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link href="${styleUri}" rel="stylesheet" />
  <title>RepoTrace</title>
</head>
<body>
  <header class="brand">
    <img class="logo" src="${logoUri}" alt="RepoTrace" />
    <div class="brand-copy">
      <h1>RepoTrace</h1>
      <p class="tagline">Investigate issues, open matching code, and assign the best collaborator.</p>
    </div>
  </header>

  <section class="card auth" id="auth-card">
    <div class="auth-row">
      <div>
        <div class="label">Repository</div>
        <strong id="auth-repo">detecting…</strong>
        <div class="muted repo-sub" id="auth-workspace">—</div>
      </div>
      <div class="auth-actions">
        <button class="btn ghost" id="btn-connect-repo">Connect Repo</button>
        <button class="btn ghost" id="btn-refresh">Refresh</button>
        <button class="btn ghost" id="btn-signin">Connect GitHub</button>
      </div>
    </div>
    <div id="auth-signed-in" class="hidden">
      <div class="signed-in-row">
        <span class="signed-in-pill">Connected as <strong id="auth-user">—</strong></span>
        <button class="btn ghost" id="btn-signout">Sign out</button>
      </div>
    </div>
    <p id="auth-help" class="muted">
      Uses RepoTrace/.env token when present. Connect GitHub if you hit rate limits.
    </p>
  </section>

  <section class="card" id="analyze-backend-card">
    <div class="section-head">
      <h2>Analyze Engine</h2>
      <span class="pill" id="analyze-backend-label">checking…</span>
    </div>
    <p class="muted" id="analyze-backend-detail">Detecting cloud/local Analyze runtime…</p>
    <div class="panel-actions">
      <button class="btn ghost block" id="btn-setup-local">Set up local Analyze</button>
    </div>
  </section>

  <section class="card">
    <div class="section-head">
      <h2>Active Issue</h2>
      <button class="linkish" id="btn-toggle-issues" type="button">All issues</button>
    </div>
    <div id="active-issue" class="active-issue"></div>
    <div id="issues-drawer" class="issues-drawer hidden">
      <p class="muted" id="issues-empty">Loading open issues…</p>
      <ul id="issues-list" class="issue-list"></ul>
    </div>
    <div class="panel-actions">
      <button class="btn primary block" id="btn-analyze">Analyze &amp; Refine</button>
    </div>
  </section>

  <section class="card">
    <h2>Predicted Skills</h2>
    <div id="skills-list" class="skills-list"></div>
  </section>

  <section class="card">
    <h2>Code Intelligence</h2>
    <ul id="code-list" class="code-list"></ul>
  </section>

  <section class="card">
    <h2>Recommended Developers</h2>
    <ul id="collab-list" class="collab-list"></ul>
  </section>

  <section class="card">
    <h2>Historical Resolutions</h2>
    <ul id="history-list" class="history-list"></ul>
  </section>

  <section class="card">
    <h2>AI Explanation</h2>
    <div id="explanation-card" class="explanation-card muted">Run Analyze &amp; Refine to generate an explanation.</div>
  </section>

  <section class="card">
    <div class="section-head">
      <h2>Activity Feed</h2>
      <button class="linkish" id="btn-toggle-activity" type="button">Show more</button>
    </div>
    <ul id="activity-list" class="activity-list"></ul>
  </section>

  <div id="status" class="status">Ready.</div>
  <div id="aria-live" class="sr-only" aria-live="polite"></div>

  <script nonce="${nonce}" src="${scriptUri}"></script>
</body>
</html>`
  }
}

function getNonce(): string {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
  let text = ''
  for (let i = 0; i < 32; i++) {
    text += chars.charAt(Math.floor(Math.random() * chars.length))
  }
  return text
}
