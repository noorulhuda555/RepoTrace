import * as vscode from 'vscode'
import type { ProgressEvent, TriageRequest, TriageResult } from '../types'
import type { AnalyzeBackendStatus } from '../services/runtimeBootstrap'
import { RuntimeBootstrap } from '../services/runtimeBootstrap'
import { WorkspaceService } from '../services/workspaceService'
import { BackendResolver } from './backendResolver'

/** Facade used by the extension — cloud first, managed local fallback. */
export class OrchestratorClient {
  private readonly resolver: BackendResolver
  readonly bootstrap: RuntimeBootstrap

  constructor(
    workspace: WorkspaceService,
    secrets: vscode.SecretStorage,
    context: vscode.ExtensionContext,
    output: vscode.OutputChannel,
  ) {
    this.bootstrap = new RuntimeBootstrap(context, context.extensionPath, output)
    this.resolver = new BackendResolver(workspace, this.bootstrap, secrets)
  }

  getStatus(): Promise<AnalyzeBackendStatus> {
    return this.resolver.getStatus()
  }

  setupLocal(onProgress?: (message: string) => void) {
    return this.bootstrap.ensureReady(onProgress)
  }

  triage(
    request: TriageRequest,
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<TriageResult> {
    return this.resolver.triage(request, onProgress, { allowPromptSetup: true })
  }
}
