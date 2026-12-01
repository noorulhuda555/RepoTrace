import { spawn } from 'child_process'
import * as fs from 'fs'
import * as path from 'path'
import * as vscode from 'vscode'
import type { ProgressEvent, TriageRequest, TriageResult } from '../types'
import { WorkspaceService } from '../services/workspaceService'

export class OrchestratorClient {
  constructor(
    private readonly workspace: WorkspaceService,
    private readonly secrets: vscode.SecretStorage,
  ) {}

  private async resolveToken(explicit?: string): Promise<string | undefined> {
    if (explicit?.trim()) {
      return explicit.trim()
    }
    const secret = await this.secrets.get('repotrace.githubToken')
    if (secret?.trim()) {
      return secret.trim()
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

  private readTokenFromEnvFile(): string | undefined {
    try {
      const envPath = path.join(this.workspace.getRepoTraceRoot(), '.env')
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
      // ignore
    }
    return undefined
  }

  async triage(
    request: TriageRequest,
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<TriageResult> {
    const python = this.workspace.getPythonPath()
    const repoRoot = this.workspace.getRepoTraceRoot()
    const token = await this.resolveToken(request.token)

    const args = [
      '-m',
      'AI_Orchestrator',
      'triage',
      '--title',
      request.title,
      '--body',
      request.body || '',
      '--workspace',
      request.workspace,
      '--progress',
      'ndjson',
      '--embed-model',
      request.embedModel || this.workspace.getEmbedModel(),
    ]

    const repo = request.repo || this.workspace.getGithubRepo()
    if (repo) {
      args.push('--repo', repo)
    }
    if (request.autoIndexHistory ?? this.workspace.getAutoIndexHistory()) {
      args.push('--auto-index-history')
    }
    if (request.autoTrainRouting ?? this.workspace.getAutoTrainRouting()) {
      args.push('--auto-train-routing')
    }
    if (request.onlySteps && request.onlySteps.length > 0) {
      args.push('--only', request.onlySteps.join(','))
    }

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      PYTHONPATH: [repoRoot, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
      PYTHONUNBUFFERED: '1',
    }
    if (token) {
      env.GITHUB_TOKEN = token
    }

    return new Promise<TriageResult>((resolve, reject) => {
      const child = spawn(python, args, {
        cwd: repoRoot,
        env,
        windowsHide: true,
      })

      let stdout = ''
      let stderr = ''
      let stderrBuf = ''

      child.stdout.on('data', (chunk: Buffer) => {
        stdout += chunk.toString('utf8')
      })

      child.stderr.on('data', (chunk: Buffer) => {
        const text = chunk.toString('utf8')
        stderr += text
        stderrBuf += text
        const lines = stderrBuf.split(/\r?\n/)
        stderrBuf = lines.pop() || ''
        for (const line of lines) {
          const trimmed = line.trim()
          if (!trimmed.startsWith('{')) {
            continue
          }
          try {
            const ev = JSON.parse(trimmed) as ProgressEvent
            if (ev.type === 'step' && onProgress) {
              onProgress(ev)
            }
          } catch {
            // ignore non-JSON stderr (model download logs, etc.)
          }
        }
      })

      child.on('error', (err) => {
        reject(
          new Error(
            `Failed to start Python (${python}): ${err.message}. Set repotrace.pythonPath.`,
          ),
        )
      })

      child.on('close', (code) => {
        const jsonText = extractJsonObject(stdout)
        if (!jsonText) {
          reject(
            new Error(
              `Orchestrator produced no JSON (exit ${code}).\n${stderr.slice(-2000)}`,
            ),
          )
          return
        }
        try {
          const result = JSON.parse(jsonText) as TriageResult
          resolve(result)
        } catch (err) {
          reject(
            new Error(
              `Failed to parse orchestrator JSON: ${(err as Error).message}\n${jsonText.slice(0, 500)}`,
            ),
          )
        }
      })
    })
  }
}

function extractJsonObject(text: string): string | null {
  const start = text.indexOf('{')
  const end = text.lastIndexOf('}')
  if (start < 0 || end < start) {
    return null
  }
  return text.slice(start, end + 1)
}
