import * as fs from 'fs'
import * as path from 'path'
import * as vscode from 'vscode'
import { OrchestratorClient } from './api/client'
import { RepoTraceViewProvider } from './providers/repoTraceView'
import { GithubAuthService } from './services/githubAuth'
import {
  addActivity,
  getSeedState,
  mergeLiveData,
  type ProductViewState,
} from './services/productState'
import { SlackService } from './services/slackService'
import { scoutWorkspaceCode } from './services/localCodeScout'
import type { CodeHit, HistoryDetail, TriageResult } from './types'
import { WorkspaceService } from './services/workspaceService'

const KEY_ASSIGNED = 'repotrace.assignedByIssue'
const KEY_ISSUE = 'repotrace.activeIssueNumber'
const KEY_ACTIVITY = 'repotrace.activity'

export function activate(context: vscode.ExtensionContext): void {
  const workspaceService = new WorkspaceService(context.extensionPath)
  const githubAuth = new GithubAuthService(context.secrets, () =>
    workspaceService.getRepoTraceRoot(),
  )
  const slack = new SlackService(() => workspaceService.getRepoTraceRoot())
  const provider = new RepoTraceViewProvider(context.extensionUri)
  const output = vscode.window.createOutputChannel('RepoTrace')
  const client = new OrchestratorClient(
    workspaceService,
    context.secrets,
    context,
    output,
  )
  const terminal = vscode.window.createTerminal('RepoTrace')
  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 100)
  const matchDecoration = vscode.window.createTextEditorDecorationType({
    isWholeLine: true,
    backgroundColor: 'rgba(0,122,204,0.12)',
    border: '1px solid rgba(0,122,204,0.45)',
    after: {
      color: new vscode.ThemeColor('descriptionForeground'),
      margin: '0 0 0 12px',
    },
  })

  let productState = getSeedState()
  const sessionResults = new Map<number, TriageResult>()

  statusBar.text = 'RepoTrace: Active'
  statusBar.command = 'repotrace.openPanel'
  statusBar.tooltip = 'Open RepoTrace'
  statusBar.show()

  context.subscriptions.push(output, terminal, statusBar, matchDecoration)
  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider(RepoTraceViewProvider.viewType, provider, {
      webviewOptions: { retainContextWhenHidden: true },
    }),
  )

  provider.onMessage(async (msg) => {
    const type = String(msg.type || '')
    if (type === 'ready' || type === 'refresh') {
      if (type === 'refresh') {
        provider.postStatus('Refreshing RepoTrace data…')
      }
      await refreshPanelState()
      return
    }
    if (type === 'signIn') {
      const user = await githubAuth.signIn()
      if (user) {
        output.appendLine(`[RepoTrace] GitHub connected as ${user.login}`)
      }
      await refreshPanelState()
      return
    }
    if (type === 'signOut') {
      await githubAuth.signOut()
      sessionResults.clear()
      await context.workspaceState.update(KEY_ISSUE, undefined)
      provider.postStatus('RepoTrace disconnected from GitHub. To fully sign out of VS Code GitHub, use Accounts > Sign Out.')
      await refreshPanelState()
      return
    }
    if (type === 'connectRepo') {
      await connectRepo()
      return
    }
    if (type === 'setupLocal') {
      await setupLocalRuntime()
      return
    }
    if (type === 'selectIssue') {
      await selectIssue(Number(msg.number || 0))
      return
    }
    if (type === 'analyze') {
      await runTriage()
      return
    }
    if (type === 'openCode') {
      await openCodeHit(Number(msg.index || 0))
      return
    }
    if (type === 'assign') {
      await assignCollaborator(String(msg.login || ''))
      return
    }
    if (type === 'unassign') {
      await unassignCollaborator(String(msg.login || ''))
      return
    }
    if (type === 'openHistory') {
      await openHistoryDetail(String(msg.id || ''))
    }
  })

  context.subscriptions.push(
    vscode.commands.registerCommand('repotrace.openPanel', async () => {
      await openRepoTracePanel()
      await refreshPanelState()
    }),
    vscode.commands.registerCommand('repotrace.signInGithub', async () => {
      await githubAuth.signIn()
      await refreshPanelState()
    }),
    vscode.commands.registerCommand('repotrace.refreshData', async () => {
      await refreshPanelState()
    }),
    vscode.commands.registerCommand('repotrace.connectRepo', async () => {
      await connectRepo()
    }),
    vscode.commands.registerCommand('repotrace.setupLocalAnalyze', async () => {
      await setupLocalRuntime()
    }),
    vscode.commands.registerCommand('repotrace.setGithubToken', async () => {
      const token = await vscode.window.showInputBox({
        title: 'RepoTrace GitHub Token',
        prompt: 'Paste a GitHub token, or leave empty to clear the saved token.',
        password: true,
        ignoreFocusOut: true,
      })
      if (token === undefined) {
        return
      }
      if (!token.trim()) {
        await context.secrets.delete('repotrace.githubToken')
        output.appendLine('[RepoTrace] Cleared saved GitHub token')
      } else {
        await context.secrets.store('repotrace.githubToken', token.trim())
        output.appendLine('[RepoTrace] Saved GitHub token')
      }
      await refreshPanelState()
    }),
    vscode.workspace.onDidChangeWorkspaceFolders(() => {
      void refreshPanelState()
    }),
  )

  async function refreshPanelState(): Promise<void> {
    const repo = await workspaceService.detectGithubRepo()
    const workspace = workspaceService.getWorkspaceFolder()
    const user = await githubAuth.getUser()
    const signedOut = await githubAuth.isSignedOut()
    let issues = productState.issues
    let collaboratorProfiles: Array<{ login: string; avatarUrl?: string; htmlUrl?: string }> = []
    const notes: string[] = []

    if (signedOut) {
      issues = []
      collaboratorProfiles = []
      notes.push('RepoTrace is signed out. Connect GitHub to load issues and collaborators.')
    } else if (repo) {
      try {
        issues = await githubAuth.fetchOpenIssues(repo)
      } catch (err) {
        notes.push(err instanceof Error ? err.message : String(err))
      }
      try {
        collaboratorProfiles = await githubAuth.fetchCollaborators(repo)
      } catch (err) {
        notes.push(err instanceof Error ? err.message : String(err))
      }
    }

    const savedIssue = context.workspaceState.get<number>(KEY_ISSUE)
    const activeIssue =
      issues.find((issue) => issue.number === savedIssue) ||
      issues[0] ||
      undefined
    const assignedLogin = activeIssue
      ? getAssignedByIssue(context, activeIssue.number)
      : undefined
    const activity = context.workspaceState.get(KEY_ACTIVITY, productState.activity)
    const cachedResult = activeIssue ? sessionResults.get(activeIssue.number) : undefined
    productState = mergeLiveData(productState, {
      repo,
      issues,
      activeIssue,
      result: cachedResult,
      collaboratorLogins: collaboratorProfiles,
      assignedLogin,
      activity,
    })
    if (!cachedResult) {
      productState = resetModuleOutputs(productState, activeIssue)
    }

    const analyzeBackend = await client.getStatus()
    provider.setState({
      user: user || undefined,
      repo,
      workspace,
      product: productState,
      analyzeBackend,
    })

    provider.postStatus(
      notes[0] ||
        `Loaded ${productState.issues.length} issue${productState.issues.length === 1 ? '' : 's'} and ${productState.collaborators.length} collaborator${productState.collaborators.length === 1 ? '' : 's'}. Analyze: ${analyzeBackend.label}.`,
    )
  }

  async function setupLocalRuntime(): Promise<void> {
    try {
      provider.postStatus('Setting up local Analyze runtime…')
      await vscode.window.withProgress(
        {
          location: vscode.ProgressLocation.Notification,
          title: 'RepoTrace local Analyze setup',
          cancellable: false,
        },
        async (progress) => {
          await client.setupLocal((message) => {
            progress.report({ message })
            provider.postStatus(message)
            output.appendLine(`[RepoTrace] ${message}`)
          })
        },
      )
      provider.postStatus('Local Analyze runtime ready.')
      await refreshPanelState()
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      provider.postError(message)
      output.appendLine(`[RepoTrace] Local setup failed: ${message}`)
      vscode.window.showErrorMessage(`RepoTrace local setup failed: ${message}`)
    }
  }

  async function selectIssue(issueNumber: number): Promise<void> {
    const issue = productState.issues.find((item) => item.number === issueNumber)
    if (!issue) {
      return
    }
    await context.workspaceState.update(KEY_ISSUE, issueNumber)
    const cachedResult = sessionResults.get(issue.number)
    productState = mergeLiveData(productState, {
      activeIssue: issue,
      result: cachedResult,
      assignedLogin: getAssignedByIssue(context, issue.number),
      activity: context.workspaceState.get(KEY_ACTIVITY, productState.activity),
    })
    if (!cachedResult) {
      productState = resetModuleOutputs(productState, issue)
    }
    provider.setState({ product: productState })
    logActivity('open', `Selected issue #${issue.number}: ${issue.title}`)
    provider.postStatus(`Active issue set to #${issue.number}.`)
  }

  async function runTriage(): Promise<void> {
    const folder = workspaceService.getWorkspaceFolder()
    if (!folder) {
      provider.postError('Open a workspace folder first.')
      return
    }
    if (!productState.activeIssue) {
      provider.postError('Select an issue first.')
      return
    }

    const repo = await workspaceService.detectGithubRepo()
    if (!repo) {
      provider.postError(
        'Connect a GitHub repo first (Connect Repo) so Code Intelligence analyzes that repository, not RepoTrace itself.',
      )
      return
    }
    const token = await githubAuth.getAccessToken()
    const issue = productState.activeIssue
    await openRepoTracePanel()
    provider.postStatus(`Analyzing issue #${issue.number}…`)

    try {
      const result = await vscode.window.withProgress(
        {
          location: vscode.ProgressLocation.Notification,
          title: 'RepoTrace',
          cancellable: false,
        },
        async (progress) => {
          progress.report({ message: `Analyzing issue #${issue.number}` })
          return client.triage(
            {
              title: issue.title,
              body: issue.body,
              workspace: folder,
              repo,
              token,
              autoIndexHistory: workspaceService.getAutoIndexHistory(),
              autoTrainRouting: workspaceService.getAutoTrainRouting(),
            },
            (ev) => {
              provider.postProgress(ev)
              progress.report({
                message: `${String((ev as { name?: string }).name || 'step')}`,
              })
            },
          )
        },
      )
      const filtered = filterResultToWorkspace(result, folder, issue.title, issue.body || '')
      sessionResults.set(issue.number, filtered)
      productState = mergeLiveData(productState, {
        repo,
        activeIssue: issue,
        result: filtered,
        assignedLogin: getAssignedByIssue(context, issue.number),
        activity: addActivity(
          context.workspaceState.get(KEY_ACTIVITY, productState.activity),
          'analyze',
          `Analyzed issue #${issue.number}: ${issue.title}`,
        ),
      })
      await context.workspaceState.update(KEY_ACTIVITY, productState.activity)
      provider.setState({ product: productState })
      output.appendLine(`[RepoTrace] Analysis complete for #${issue.number}`)
      const codeCount = filtered.code?.results?.length || 0
      provider.postStatus(
        `Analysis complete for #${issue.number}. ${codeCount} code hit${codeCount === 1 ? '' : 's'} in this workspace.`,
      )
      if (slack.notifyOnAnalyze()) {
        const topDev = result.routing?.developers?.[0]?.login
        const topSkill = result.skills?.skills?.[0]?.name
        await notifySlack(
          [
            `RepoTrace analyzed #${issue.number} in ${repo || 'workspace'}`,
            `*${issue.title}*`,
            topSkill ? `Top skill: ${topSkill}` : undefined,
            topDev ? `Top recommended: @${topDev}` : undefined,
          ]
            .filter(Boolean)
            .join('\n'),
        )
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      provider.postError(message)
      output.appendLine(`[RepoTrace] Analysis failed: ${message}`)
      vscode.window.showErrorMessage(`RepoTrace failed: ${message}`)
    }
  }

  async function openCodeHit(index: number): Promise<void> {
    const hit = productState.code[index]
    if (!hit) {
      provider.postError('Run Analyze & Refine first to get real code matches.')
      return
    }
    const folder = workspaceService.getWorkspaceFolder()
    if (!folder) {
      provider.postError('Open the target repository as the workspace first.')
      return
    }
    const filePath = resolveWorkspaceFile(folder, hit.path)
    if (!filePath) {
      provider.postError(
        `File not found in the connected workspace: ${hit.path}. Re-run Analyze after connecting the correct repo.`,
      )
      return
    }
    try {
      const doc = await vscode.workspace.openTextDocument(filePath)
      const editor = await vscode.window.showTextDocument(doc, {
        preview: false,
        preserveFocus: false,
      })
      const startLine = Math.max(0, (hit.start_line || 1) - 1)
      const endLine = Math.max(startLine, (hit.end_line || hit.start_line || 1) - 1)
      const start = new vscode.Position(startLine, 0)
      const end = new vscode.Position(
        Math.min(endLine, doc.lineCount - 1),
        doc.lineAt(Math.min(endLine, doc.lineCount - 1)).text.length,
      )
      editor.selection = new vscode.Selection(start, end)
      editor.revealRange(new vscode.Range(start, end), vscode.TextEditorRevealType.InCenter)
      editor.setDecorations(matchDecoration, [
        {
          range: new vscode.Range(start, end),
          hoverMessage: `RepoTrace issue match: ${Math.round((hit.score || 0) * 100)}%`,
          renderOptions: {
            after: {
              contentText: `RepoTrace: ${Math.round((hit.score || 0) * 100)}% issue match`,
            },
          },
        },
      ])
      const relative = path.relative(folder, filePath).replace(/\\/g, '/')
      logActivity(
        'open',
        `Opened ${relative}:${hit.start_line || 1}-${hit.end_line || hit.start_line || 1}`,
      )
      provider.postStatus(`Opened ${relative}`)
    } catch {
      provider.postError(`Could not open file in workspace: ${hit.path}`)
    }
  }

  async function assignCollaborator(login: string): Promise<void> {
    if (!login) {
      return
    }
    const issue = productState.activeIssue
    if (!issue) {
      provider.postError('Select an issue before assigning a collaborator.')
      return
    }
    const repo = await workspaceService.detectGithubRepo()
    if (!repo) {
      provider.postError('Set repotrace.githubRepo or open a GitHub-linked workspace to assign.')
      return
    }
    const previousLogin = getAssignedByIssue(context, issue.number)
    try {
      if (previousLogin && previousLogin !== login) {
        await githubAuth.unassignIssue(repo, issue.number, [previousLogin])
      }
      await githubAuth.assignIssue(repo, issue.number, [login])
      await githubAuth.commentOnIssue(
        repo,
        issue.number,
        `@${login} RepoTrace assigned this issue to you based on issue history, code intelligence, and collaborator fit.`,
      )
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      provider.postError(message)
      output.appendLine(`[RepoTrace] Assignment failed: ${message}`)
      return
    }
    await setAssignedByIssue(context, issue.number, login)
    const message = `Assigned ${login} to issue #${issue.number}`
    const activity = addActivity(
      context.workspaceState.get(KEY_ACTIVITY, productState.activity),
      'assign',
      message,
    )
    await context.workspaceState.update(KEY_ACTIVITY, activity)
    productState = mergeLiveData(productState, {
      assignedLogin: login,
      activity,
    })
    provider.setState({ product: productState })
    output.appendLine(`[RepoTrace] ${message}`)
    terminal.sendText(`echo [RepoTrace] ${message}`, true)
    provider.postStatus(message)
    await notifySlack(
      `RepoTrace assigned @${login} to #${issue.number} in ${repo}\n*${issue.title}*`,
    )
  }

  async function unassignCollaborator(login: string): Promise<void> {
    const issue = productState.activeIssue
    if (!issue) {
      provider.postError('Select an issue before changing assignment.')
      return
    }
    const repo = await workspaceService.detectGithubRepo()
    if (!repo) {
      provider.postError('Set repotrace.githubRepo or open a GitHub-linked workspace to unassign.')
      return
    }
    try {
      await githubAuth.unassignIssue(repo, issue.number, [login])
      await githubAuth.commentOnIssue(
        repo,
        issue.number,
        `@${login} RepoTrace removed the assignment on this issue.`,
      )
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      provider.postError(message)
      output.appendLine(`[RepoTrace] Unassignment failed: ${message}`)
      return
    }
    const message = `Unassigned ${login} from issue #${issue.number}`
    await setAssignedByIssue(context, issue.number, undefined)
    const activity = addActivity(
      context.workspaceState.get(KEY_ACTIVITY, productState.activity),
      'unassign',
      message,
    )
    await context.workspaceState.update(KEY_ACTIVITY, activity)
    productState = mergeLiveData(productState, {
      assignedLogin: undefined,
      activity,
    })
    provider.setState({ product: productState })
    output.appendLine(`[RepoTrace] ${message}`)
    terminal.sendText(`echo [RepoTrace] ${message}`, true)
    provider.postStatus(message)
    await notifySlack(
      `RepoTrace unassigned @${login} from #${issue.number} in ${repo}\n*${issue.title}*`,
    )
  }

  async function openHistoryDetail(id: string): Promise<void> {
    const item = productState.history.find((entry) => entry.id === id)
    if (!item) {
      provider.postError('Run Analyze & Refine first to load historical resolutions.')
      return
    }
    const repo = await workspaceService.detectGithubRepo()
    let detail: HistoryDetail = item
    if (repo) {
      try {
        const realDetail = await githubAuth.fetchPullRequestDetail(repo, item.id)
        if (realDetail) {
          detail = {
            ...item,
            ...realDetail,
          }
        }
      } catch (err) {
        output.appendLine(
          `[RepoTrace] Could not load real history detail for ${item.id}: ${err instanceof Error ? err.message : String(err)}`,
        )
      }
    }
    const panel = vscode.window.createWebviewPanel(
      'repotrace.historyDetail',
      `RepoTrace ${detail.id}`,
      vscode.ViewColumn.Beside,
      { enableScripts: false },
    )
    panel.webview.html = renderHistoryPanel(detail)
    logActivity('open', `Opened historical resolution ${detail.id}`)
  }

  async function openRepoTracePanel(): Promise<void> {
    await vscode.commands.executeCommand('workbench.view.extension.repotrace')
  }

  async function connectRepo(): Promise<void> {
    const current = workspaceService.getGithubRepo() || (await workspaceService.detectGithubRepo())
    const value = await vscode.window.showInputBox({
      title: 'RepoTrace Connect Repo',
      prompt: 'Enter GitHub owner/repo for this workspace',
      value: current,
      ignoreFocusOut: true,
    })
    if (value === undefined) {
      return
    }
    await workspaceService.setGithubRepo(value.trim())
    output.appendLine(`[RepoTrace] Connected repo: ${value.trim() || '(cleared)'}`)
    await refreshPanelState()
  }

  function logActivity(kind: 'assign' | 'unassign' | 'analyze' | 'open', message: string): void {
    const activity = addActivity(
      context.workspaceState.get(KEY_ACTIVITY, productState.activity),
      kind,
      message,
    )
    void context.workspaceState.update(KEY_ACTIVITY, activity)
    productState = { ...productState, activity }
    provider.setState({ product: productState })
    output.appendLine(`[RepoTrace] ${message}`)
  }

  async function notifySlack(text: string): Promise<void> {
    try {
      if (!slack.getWebhookUrl()) {
        output.appendLine(
          '[RepoTrace] Slack skipped: repotrace.slackWebhookUrl is empty. Set it under User Settings.',
        )
        return
      }
      const sent = await slack.notify(text)
      if (sent) {
        output.appendLine('[RepoTrace] Slack notification sent')
        provider.postStatus('Slack notification sent.')
        void vscode.window.showInformationMessage('RepoTrace: Slack notification sent.')
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      output.appendLine(`[RepoTrace] Slack notification failed: ${message}`)
      provider.postError(`Slack notification failed: ${message}`)
      void vscode.window.showErrorMessage(`RepoTrace Slack failed: ${message}`)
    }
  }
}

function renderHistoryPanel(item: HistoryDetail): string {
  const diff = (item.diff || [])
    .map((line) => {
      const cls =
        line.kind === 'add' ? 'add' : line.kind === 'remove' ? 'remove' : 'context'
      return `<div class="diff-line ${cls}">${escapeHtml(line.text)}</div>`
    })
    .join('')

  return `<!doctype html>
  <html>
  <head>
    <style>
      body { font-family: var(--vscode-font-family); padding: 16px; color: var(--vscode-editor-foreground); background: var(--vscode-editor-background); }
      .meta { color: var(--vscode-descriptionForeground); margin-bottom: 12px; }
      .diff { border: 1px solid var(--vscode-panel-border); border-radius: 8px; overflow: hidden; }
      .diff-line { font-family: var(--vscode-editor-font-family, monospace); padding: 6px 10px; white-space: pre-wrap; }
      .diff-line.add { background: rgba(63, 185, 80, 0.14); color: #3fb950; }
      .diff-line.remove { background: rgba(248, 81, 73, 0.14); color: #f85149; }
      .diff-line.context { background: transparent; }
    </style>
  </head>
  <body>
    <h2>${escapeHtml(item.id)}: ${escapeHtml(item.title)}</h2>
    <div class="meta">${escapeHtml(item.author || '')} · ${escapeHtml(item.merged || '')} · ${item.similarity}% similarity</div>
    <p>${escapeHtml(item.summary || '')}</p>
    <div class="diff">${diff}</div>
  </body>
  </html>`
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
}

function resetModuleOutputs(
  state: ProductViewState,
  activeIssue: ProductViewState['activeIssue'],
): ProductViewState {
  return {
    ...state,
    activeIssue,
    analyzed: false,
    skills: [],
    code: [],
    history: [],
    explanation: undefined,
    collaborators: state.collaborators.map((person) => ({
      ...person,
      match: undefined,
      expertise: '',
    })),
  }
}

function filterResultToWorkspace(
  result: TriageResult,
  folder: string,
  title: string,
  body: string,
): TriageResult {
  const hits = result.code?.results || []
  let filtered = hits.filter((hit) => Boolean(resolveWorkspaceFile(folder, hit.path || '')))

  // Cloud/old backends may return RepoTrace-server paths. Fall back to local workspace scout.
  if (!filtered.length) {
    filtered = scoutWorkspaceCode(folder, title, body)
  }

  const next: TriageResult = {
    ...result,
    workspace: folder,
    code: {
      ...result.code,
      results: filtered,
    },
  }
  return sanitizeRecommendation(next, filtered)
}

function sanitizeRecommendation(result: TriageResult, codeHits: CodeHit[]): TriageResult {
  const rec = result.recommendation
  if (!rec) {
    return result
  }
  const blob = `${rec.recommendation || ''}\n${rec.explanation || ''}`
  const foreign =
    /AI_Orchestrator|AI_issue_understanding|AI_Recommendation|CodeIntelligence|Skill_classification|Historical_Knowledge|Issue_Routing|reranker\.py|github_client\.py/i.test(
      blob,
    )
  if (!foreign && codeHits.length) {
    return result
  }

  const top = codeHits[0]
  if (!top) {
    return {
      ...result,
      recommendation: {
        ...rec,
        recommendation:
          'No matching source file was found in the connected workspace. Confirm Connect Repo matches the open folder, then re-run Analyze.',
        explanation:
          'Code Intelligence only searches files inside your open workspace. Foreign/server paths were ignored.',
        action_items: [
          'Verify the open folder is the connected GitHub repository.',
          'Re-run Analyze & Refine.',
        ],
      },
    }
  }

  return {
    ...result,
    recommendation: {
      ...rec,
      recommendation: `Investigate ${top.path}:${top.start_line || 1} in the connected repository.`,
      explanation: `Code Intelligence localized this issue to ${top.path} using files from your open workspace only.`,
      action_items: [
        `Open ${top.path} and inspect the reported lines.`,
        'Verify the issue description against that file (headers, libraries, symbols).',
      ],
      highlights: {
        ...(rec.highlights || {}),
        files: [
          {
            path: top.path,
            line: top.start_line || 1,
            score: top.score || 0,
            name: top.path.split('/').pop(),
          },
        ],
      },
    },
  }
}

function resolveWorkspaceFile(folder: string, relativePath: string): string | undefined {
  const cleaned = relativePath.replace(/^[/\\]+/, '').replace(/\\/g, '/')
  if (!cleaned) {
    return undefined
  }
  const direct = path.join(folder, cleaned)
  if (fs.existsSync(direct)) {
    return direct
  }
  const base = path.basename(cleaned)
  const matches = walkFindByBasename(folder, base, 8000)
  return matches[0]
}

function walkFindByBasename(
  root: string,
  basename: string,
  budget: number,
): string[] {
  const found: string[] = []
  const stack = [root]
  let seen = 0
  while (stack.length && seen < budget && found.length < 5) {
    const current = stack.pop()!
    let entries: fs.Dirent[]
    try {
      entries = fs.readdirSync(current, { withFileTypes: true })
    } catch {
      continue
    }
    for (const entry of entries) {
      if (entry.name === '.git' || entry.name === 'node_modules' || entry.name === '.venv') {
        continue
      }
      const full = path.join(current, entry.name)
      seen += 1
      if (entry.isDirectory()) {
        stack.push(full)
      } else if (entry.name === basename) {
        found.push(full)
      }
      if (seen >= budget) {
        break
      }
    }
  }
  return found
}

export function deactivate(): void {
  // no-op
}

function getAssignedByIssue(
  context: vscode.ExtensionContext,
  issueNumber: number,
): string | undefined {
  const map = context.workspaceState.get<Record<string, string>>(KEY_ASSIGNED, {})
  return map[String(issueNumber)]
}

async function setAssignedByIssue(
  context: vscode.ExtensionContext,
  issueNumber: number,
  login: string | undefined,
): Promise<void> {
  const map = {
    ...context.workspaceState.get<Record<string, string>>(KEY_ASSIGNED, {}),
  }
  if (login) {
    map[String(issueNumber)] = login
  } else {
    delete map[String(issueNumber)]
  }
  await context.workspaceState.update(KEY_ASSIGNED, map)
}
