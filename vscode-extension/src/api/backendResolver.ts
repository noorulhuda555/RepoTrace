import * as vscode from 'vscode'
import type { ProgressEvent, TriageRequest, TriageResult } from '../types'
import {
  RuntimeBootstrap,
  type AnalyzeBackendStatus,
} from '../services/runtimeBootstrap'
import { WorkspaceService } from '../services/workspaceService'
import { CloudTriageClient } from './cloudClient'
import { LocalTriageClient } from './localClient'

export class BackendResolver {
  private readonly local = new LocalTriageClient()

  constructor(
    private readonly workspace: WorkspaceService,
    private readonly bootstrap: RuntimeBootstrap,
    private readonly secrets: vscode.SecretStorage,
  ) {}

  getApiUrl(): string {
    return vscode.workspace.getConfiguration('repotrace').get<string>('apiUrl')?.trim() || ''
  }

  preferCloud(): boolean {
    return vscode.workspace.getConfiguration('repotrace').get<boolean>('preferCloud') ?? true
  }

  async getStatus(): Promise<AnalyzeBackendStatus> {
    const apiUrl = this.getApiUrl()
    const cloudConfigured = Boolean(apiUrl)
    let cloudHealthy = false
    if (cloudConfigured && this.preferCloud()) {
      cloudHealthy = await new CloudTriageClient(apiUrl).healthCheck()
      if (cloudHealthy) {
        return {
          mode: 'cloud',
          label: 'Cloud',
          detail: `Using ${apiUrl}`,
          localReady: this.bootstrap.isLocalReady(),
          cloudConfigured,
          cloudHealthy,
        }
      }
    }

    const overrideRoot = vscode.workspace
      .getConfiguration('repotrace')
      .get<string>('repoRoot')
      ?.trim()
    const runtime = this.bootstrap.getLocalRuntimePaths({
      pythonPath: this.workspace.getPythonPath(),
      repoRoot: overrideRoot || undefined,
    })

    if (runtime) {
      return {
        mode: 'local',
        label: 'Local ready',
        detail: `Python: ${runtime.pythonPath}`,
        localReady: true,
        cloudConfigured,
        cloudHealthy,
      }
    }

    return {
      mode: 'setup_required',
      label: 'Setup required',
      detail: cloudConfigured
        ? 'Cloud API unreachable. Set up local Analyze or check repotrace.apiUrl.'
        : 'Set up local Analyze (one-time) or configure repotrace.apiUrl for cloud.',
      localReady: false,
      cloudConfigured,
      cloudHealthy,
    }
  }

  async triage(
    request: TriageRequest,
    onProgress?: (ev: ProgressEvent) => void,
    options?: { allowPromptSetup?: boolean },
  ): Promise<TriageResult> {
    const apiUrl = this.getApiUrl()
    if (apiUrl && this.preferCloud()) {
      const cloud = new CloudTriageClient(apiUrl)
      if (await cloud.healthCheck()) {
        return cloud.triage(request, onProgress)
      }
    }

    const overrideRoot = vscode.workspace
      .getConfiguration('repotrace')
      .get<string>('repoRoot')
      ?.trim()
    let runtime = this.bootstrap.getLocalRuntimePaths({
      pythonPath: this.workspace.getPythonPath(),
      repoRoot: overrideRoot || undefined,
    })

    if (!runtime) {
      if (options?.allowPromptSetup === false) {
        throw new Error(
          'Local Analyze is not set up. Click "Set up local Analyze" in the RepoTrace sidebar, or set repotrace.apiUrl.',
        )
      }
      const choice = await vscode.window.showInformationMessage(
        'RepoTrace needs a one-time local Analyze setup (or a cloud API URL). Continue?',
        'Set up local Analyze',
        'Cancel',
      )
      if (choice !== 'Set up local Analyze') {
        throw new Error('Analyze cancelled. Set up local Analyze or configure repotrace.apiUrl.')
      }
      runtime = await this.bootstrap.ensureReady((message) => {
        onProgress?.({
          type: 'step',
          id: 'setup',
          name: 'Local setup',
          status: 'running',
          detail: message,
        })
      })
    }

    const token = await this.resolveToken(request.token)
    return this.local.triage(
      request,
      runtime,
      {
        embedModel: this.workspace.getEmbedModel(),
        autoIndexHistory: this.workspace.getAutoIndexHistory(),
        autoTrainRouting: this.workspace.getAutoTrainRouting(),
        token,
        repo: request.repo || this.workspace.getGithubRepo(),
      },
      onProgress,
    )
  }

  private async resolveToken(explicit?: string): Promise<string | undefined> {
    if (explicit?.trim()) {
      return explicit.trim()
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
    return process.env.GITHUB_TOKEN || process.env.GH_TOKEN || undefined
  }
}
