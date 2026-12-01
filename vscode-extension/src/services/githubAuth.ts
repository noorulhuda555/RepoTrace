import * as fs from 'fs'
import * as path from 'path'
import * as vscode from 'vscode'

export type GithubUser = {
  login: string
  name?: string
  avatarUrl?: string
}

export type GithubContributor = {
  login: string
  contributions: number
  avatarUrl?: string
  htmlUrl?: string
}

export type GithubCollaborator = {
  login: string
  avatarUrl?: string
  htmlUrl?: string
  available: boolean
}

export type GithubIssue = {
  number: number
  title: string
  body: string
  state: string
  htmlUrl?: string
  user?: string
  labels: string[]
  comments: number
  updatedAt?: string
}

export type GithubPullRequestDetail = {
  id: string
  title: string
  author?: string
  merged?: string
  summary: string
  diff: Array<{ kind: 'add' | 'remove' | 'context'; text: string }>
}

export type GithubAssignmentResult = {
  assignees: string[]
}

const SCOPES = ['repo', 'read:user', 'read:org']
const KEY_SIGNED_OUT_OVERRIDE = 'repotrace.signedOutOverride'

export class GithubAuthService {
  constructor(
    private readonly secrets: vscode.SecretStorage,
    private readonly getRepoTraceRoot: () => string,
  ) {}

  async getSession(createIfNone = false): Promise<vscode.AuthenticationSession | undefined> {
    try {
      return await vscode.authentication.getSession('github', SCOPES, {
        createIfNone,
        silent: !createIfNone,
      })
    } catch {
      return undefined
    }
  }

  async signIn(): Promise<GithubUser | undefined> {
    const session = await this.getSession(true)
    if (!session) {
      return undefined
    }
    await this.secrets.delete(KEY_SIGNED_OUT_OVERRIDE)
    await this.secrets.store('repotrace.githubToken', session.accessToken)
    return {
      login: session.account.label,
      name: session.account.label,
    }
  }

  async signOut(): Promise<void> {
    await this.secrets.delete('repotrace.githubToken')
    await this.secrets.store(KEY_SIGNED_OUT_OVERRIDE, '1')
  }

  async isSignedOut(): Promise<boolean> {
    return this.isSignedOutOverride()
  }

  /** Session → SecretStorage → settings → RepoTrace/.env → process env */
  async getAccessToken(): Promise<string | undefined> {
    const signedOutOverride = await this.isSignedOutOverride()
    if (!signedOutOverride) {
      const session = await this.getSession(false)
      if (session?.accessToken) {
        await this.secrets.store('repotrace.githubToken', session.accessToken)
        return session.accessToken
      }
    } else {
      return undefined
    }

    const secret = (await this.secrets.get('repotrace.githubToken'))?.trim()
    if (secret) {
      return secret
    }

    const cfg = vscode.workspace
      .getConfiguration('repotrace')
      .get<string>('githubToken')
      ?.trim()
    if (cfg) {
      return cfg
    }

    const fromEnvFile = this.readTokenFromEnvFile()
    if (fromEnvFile) {
      return fromEnvFile
    }

    return process.env.GITHUB_TOKEN || process.env.GH_TOKEN || undefined
  }

  async getUser(): Promise<GithubUser | undefined> {
    const signedOutOverride = await this.isSignedOutOverride()
    if (signedOutOverride) {
      return undefined
    }
    const session = await this.getSession(false)
    if (session) {
      return { login: session.account.label, name: session.account.label }
    }

    const token = await this.getAccessToken()
    if (!token) {
      return undefined
    }
    try {
      const data = await this.apiGet<{ login?: string; name?: string; avatar_url?: string }>(
        'https://api.github.com/user',
        token,
      )
      if (!data.login) {
        return undefined
      }
      return {
        login: data.login,
        name: data.name || data.login,
        avatarUrl: data.avatar_url,
      }
    } catch {
      return { login: 'token-auth' }
    }
  }

  async fetchContributors(repo: string): Promise<GithubContributor[]> {
    if (!repo.includes('/')) {
      return []
    }
    const data = await this.apiGet<
      Array<{
        login?: string
        contributions?: number
        avatar_url?: string
        html_url?: string
        type?: string
      }>
    >(`https://api.github.com/repos/${repo}/contributors?per_page=30`)

    return data
      .filter((c) => c.login && c.type !== 'Bot' && !String(c.login).endsWith('[bot]'))
      .map((c) => ({
        login: c.login || '',
        contributions: c.contributions || 0,
        avatarUrl: c.avatar_url,
        htmlUrl: c.html_url,
      }))
  }

  async fetchCollaborators(repo: string): Promise<GithubCollaborator[]> {
    if (!repo.includes('/')) {
      return []
    }
    try {
      const data = await this.apiGet<
        Array<{
          login?: string
          avatar_url?: string
          html_url?: string
        }>
      >(`https://api.github.com/repos/${repo}/assignees?per_page=30`)

      return data
        .filter((c) => c.login)
        .map((c) => ({
          login: c.login || '',
          avatarUrl: c.avatar_url,
          htmlUrl: c.html_url,
          available: true,
        }))
    } catch {
      const contributors = await this.fetchContributors(repo)
      return contributors.map((c) => ({
        login: c.login,
        avatarUrl: c.avatarUrl,
        htmlUrl: c.htmlUrl,
        available: true,
      }))
    }
  }

  async fetchOpenIssues(repo: string): Promise<GithubIssue[]> {
    if (!repo.includes('/')) {
      return []
    }
    const data = await this.apiGet<
      Array<{
        number?: number
        title?: string
        body?: string | null
        state?: string
        html_url?: string
        user?: { login?: string }
        labels?: Array<{ name?: string } | string>
        comments?: number
        updated_at?: string
        pull_request?: unknown
      }>
    >(
      `https://api.github.com/repos/${repo}/issues?state=open&per_page=30&sort=updated`,
    )

    return data
      .filter((issue) => !issue.pull_request && issue.number != null)
      .map((issue) => ({
        number: issue.number || 0,
        title: issue.title || `Issue #${issue.number}`,
        body: issue.body || '',
        state: issue.state || 'open',
        htmlUrl: issue.html_url,
        user: issue.user?.login,
        labels: (issue.labels || [])
          .map((label) => (typeof label === 'string' ? label : label.name || ''))
          .filter(Boolean),
        comments: issue.comments || 0,
        updatedAt: issue.updated_at,
      }))
  }

  async fetchPullRequestDetail(
    repo: string,
    id: string,
  ): Promise<GithubPullRequestDetail | undefined> {
    if (!repo.includes('/')) {
      return undefined
    }
    const match = id.match(/PR\D*(\d+)/i)
    if (!match) {
      return undefined
    }
    const number = match[1]
    const pr = await this.apiGet<{
      number?: number
      title?: string
      body?: string | null
      user?: { login?: string }
      merged_at?: string | null
    }>(`https://api.github.com/repos/${repo}/pulls/${number}`)
    const files = await this.apiGet<
      Array<{
        patch?: string
      }>
    >(`https://api.github.com/repos/${repo}/pulls/${number}/files?per_page=20`)

    const diff = files
      .flatMap((file) => (file.patch || '').split(/\r?\n/))
      .filter(Boolean)
      .slice(0, 80)
      .map((line) => ({
        kind: line.startsWith('+')
          ? 'add'
          : line.startsWith('-')
            ? 'remove'
            : 'context',
        text: line,
      })) as GithubPullRequestDetail['diff']

    return {
      id: `PR #${number}`,
      title: pr.title || `Pull Request #${number}`,
      author: pr.user?.login,
      merged: pr.merged_at ? new Date(pr.merged_at).toLocaleDateString() : undefined,
      summary: pr.body || 'No PR description available.',
      diff,
    }
  }

  async assignIssue(
    repo: string,
    issueNumber: number,
    assignees: string[],
  ): Promise<GithubAssignmentResult> {
    const token = await this.getAccessToken()
    if (!token) {
      throw new Error('GitHub token required to assign collaborators.')
    }
    return this.apiRequest<GithubAssignmentResult>(
      `https://api.github.com/repos/${repo}/issues/${issueNumber}/assignees`,
      {
        method: 'POST',
        body: JSON.stringify({ assignees }),
      },
      token,
    )
  }

  async unassignIssue(
    repo: string,
    issueNumber: number,
    assignees: string[],
  ): Promise<GithubAssignmentResult> {
    const token = await this.getAccessToken()
    if (!token) {
      throw new Error('GitHub token required to unassign collaborators.')
    }
    return this.apiRequest<GithubAssignmentResult>(
      `https://api.github.com/repos/${repo}/issues/${issueNumber}/assignees`,
      {
        method: 'DELETE',
        body: JSON.stringify({ assignees }),
      },
      token,
    )
  }

  async commentOnIssue(repo: string, issueNumber: number, body: string): Promise<void> {
    const token = await this.getAccessToken()
    if (!token) {
      throw new Error('GitHub token required to notify collaborators.')
    }
    await this.apiRequest(
      `https://api.github.com/repos/${repo}/issues/${issueNumber}/comments`,
      {
        method: 'POST',
        body: JSON.stringify({ body }),
      },
      token,
    )
  }

  private readTokenFromEnvFile(): string | undefined {
    try {
      const root = this.getRepoTraceRoot()
      const envPath = path.join(root, '.env')
      if (!fs.existsSync(envPath)) {
        return undefined
      }
      const text = fs.readFileSync(envPath, 'utf8')
      for (const rawLine of text.split(/\r?\n/)) {
        const line = rawLine.trim()
        if (!line || line.startsWith('#')) {
          continue
        }
        const match = line.match(/^(?:export\s+)?(GITHUB_TOKEN|GH_TOKEN)\s*=\s*(.*)$/)
        if (!match) {
          continue
        }
        let value = match[2].trim()
        if (
          (value.startsWith('"') && value.endsWith('"')) ||
          (value.startsWith("'") && value.endsWith("'"))
        ) {
          value = value.slice(1, -1)
        }
        if (value) {
          return value
        }
      }
    } catch {
      // ignore missing/unreadable .env
    }
    return undefined
  }

  private async isSignedOutOverride(): Promise<boolean> {
    return (await this.secrets.get(KEY_SIGNED_OUT_OVERRIDE)) === '1'
  }

  private async apiGet<T>(url: string, tokenOverride?: string): Promise<T> {
    return this.apiRequest<T>(url, { method: 'GET' }, tokenOverride)
  }

  private async apiRequest<T>(
    url: string,
    init: { method: string; body?: string },
    tokenOverride?: string,
  ): Promise<T> {
    const token = tokenOverride || (await this.getAccessToken())
    const headers: Record<string, string> = {
      Accept: 'application/vnd.github+json',
      'User-Agent': 'RepoTrace-VSCode',
      'X-GitHub-Api-Version': '2022-11-28',
      'Content-Type': 'application/json',
    }
    if (token) {
      headers.Authorization = `Bearer ${token}`
    }

    const res = await fetch(url, { ...init, headers })
    if (!res.ok) {
      const body = await res.text()
      if (res.status === 403 && /rate limit/i.test(body)) {
        throw new Error(
          token
            ? 'GitHub API rate limit hit even with a token. Wait a bit, then refresh.'
            : 'GitHub rate limit hit (unauthenticated). Click Connect GitHub, or put GITHUB_TOKEN in RepoTrace/.env.',
        )
      }
      if (res.status === 401 || res.status === 403) {
        throw new Error('GitHub permission denied. Use a token that can assign issues in this repo.')
      }
      throw new Error(`GitHub API ${res.status}: ${body.slice(0, 300)}`)
    }
    if (res.status === 204) {
      return undefined as T
    }
    return (await res.json()) as T
  }
}
