import { execFile } from 'child_process'
import * as fs from 'fs'
import * as path from 'path'
import { promisify } from 'util'
import * as vscode from 'vscode'

const execFileAsync = promisify(execFile)

export class WorkspaceService {
  constructor(private readonly extensionPath: string) {}

  getWorkspaceFolder(): string | undefined {
    const folder = vscode.workspace.workspaceFolders?.[0]
    return folder?.uri.fsPath
  }

  /** Detect owner/name from git remote origin, else settings. */
  async detectGithubRepo(): Promise<string> {
    const configured = this.getGithubRepo()
    if (configured) {
      return configured
    }
    const folder = this.getWorkspaceFolder()
    if (!folder) {
      return ''
    }
    try {
      const { stdout } = await execFileAsync(
        'git',
        ['-C', folder, 'remote', 'get-url', 'origin'],
        { windowsHide: true },
      )
      return parseGithubRepo(stdout.trim())
    } catch {
      return ''
    }
  }

  /**
   * RepoTrace monorepo root (contains AI_Orchestrator/).
   * Config override → walk up from extension → sibling of vscode-extension.
   */
  getRepoTraceRoot(): string {
    const configured = vscode.workspace
      .getConfiguration('repotrace')
      .get<string>('repoRoot')
      ?.trim()
    if (configured && fs.existsSync(path.join(configured, 'AI_Orchestrator'))) {
      return configured
    }

    // Packaged extension lives in vscode-extension/; monorepo is parent.
    const candidates = [
      path.resolve(this.extensionPath, '..'),
      path.resolve(this.extensionPath, '../..'),
      path.resolve(this.extensionPath),
    ]
    for (const candidate of candidates) {
      if (fs.existsSync(path.join(candidate, 'AI_Orchestrator'))) {
        return candidate
      }
    }
    return path.resolve(this.extensionPath, '..')
  }

  getGithubRepo(): string {
    return (
      vscode.workspace.getConfiguration('repotrace').get<string>('githubRepo')?.trim() ||
      ''
    )
  }

  async setGithubRepo(repo: string): Promise<void> {
    const target = vscode.workspace.workspaceFolders?.[0]
      ? vscode.ConfigurationTarget.WorkspaceFolder
      : vscode.ConfigurationTarget.Workspace
    await vscode.workspace.getConfiguration('repotrace').update('githubRepo', repo.trim(), target)
  }

  getPythonPath(): string {
    return (
      vscode.workspace.getConfiguration('repotrace').get<string>('pythonPath')?.trim() ||
      'python'
    )
  }

  getEmbedModel(): string {
    return (
      vscode.workspace.getConfiguration('repotrace').get<string>('embedModel')?.trim() ||
      'sentence-transformers/all-MiniLM-L6-v2'
    )
  }

  getAutoIndexHistory(): boolean {
    return (
      vscode.workspace.getConfiguration('repotrace').get<boolean>('autoIndexHistory') ??
      false
    )
  }

  getAutoTrainRouting(): boolean {
    return (
      vscode.workspace.getConfiguration('repotrace').get<boolean>('autoTrainRouting') ??
      false
    )
  }
}

export function parseGithubRepo(remote: string): string {
  // git@github.com:owner/name.git  OR  https://github.com/owner/name.git
  const cleaned = remote.trim().replace(/\.git$/i, '')
  const ssh = cleaned.match(/github\.com[:/]([^/]+)\/([^/]+)$/i)
  if (ssh) {
    return `${ssh[1]}/${ssh[2]}`
  }
  try {
    const url = new URL(cleaned)
    if (!/github\.com$/i.test(url.hostname)) {
      return ''
    }
    const parts = url.pathname.replace(/^\/+/, '').split('/')
    if (parts.length >= 2) {
      return `${parts[0]}/${parts[1]}`
    }
  } catch {
    // ignore
  }
  return ''
}
