import { spawn } from 'child_process'
import * as path from 'path'
import type { ProgressEvent, TriageRequest, TriageResult } from '../types'

export type LocalRuntimePaths = {
  pythonPath: string
  moduleRoot: string
  cwd: string
}

export class LocalTriageClient {
  async triage(
    request: TriageRequest,
    runtime: LocalRuntimePaths,
    options: {
      embedModel: string
      autoIndexHistory: boolean
      autoTrainRouting: boolean
      token?: string
      repo?: string
    },
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<TriageResult> {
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
      request.embedModel || options.embedModel,
    ]

    const repo = request.repo || options.repo || ''
    if (repo) {
      args.push('--repo', repo)
    }
    if (request.autoIndexHistory ?? options.autoIndexHistory) {
      args.push('--auto-index-history')
    }
    if (request.autoTrainRouting ?? options.autoTrainRouting) {
      args.push('--auto-train-routing')
    }
    if (request.onlySteps && request.onlySteps.length > 0) {
      args.push('--only', request.onlySteps.join(','))
    }

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      PYTHONPATH: [runtime.moduleRoot, process.env.PYTHONPATH]
        .filter(Boolean)
        .join(path.delimiter),
      PYTHONUNBUFFERED: '1',
    }
    const token = request.token || options.token
    if (token) {
      env.GITHUB_TOKEN = token
    }

    return new Promise<TriageResult>((resolve, reject) => {
      const child = spawn(runtime.pythonPath, args, {
        cwd: runtime.cwd,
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
            // ignore non-JSON stderr
          }
        }
      })

      child.on('error', (err) => {
        reject(
          new Error(
            `Failed to start local Analyze runtime (${runtime.pythonPath}): ${err.message}`,
          ),
        )
      })

      child.on('close', (code) => {
        const jsonText = extractJsonObject(stdout)
        if (!jsonText) {
          const hint = /No module named AI_Orchestrator/i.test(stderr)
            ? '\nLocal Analyze runtime is incomplete. Click "Set up local Analyze" in the RepoTrace sidebar.'
            : ''
          reject(
            new Error(
              `Orchestrator produced no JSON (exit ${code}).\n${stderr.slice(-2000)}${hint}`,
            ),
          )
          return
        }
        try {
          resolve(JSON.parse(jsonText) as TriageResult)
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
