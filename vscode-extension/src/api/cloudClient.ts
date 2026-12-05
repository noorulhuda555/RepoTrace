import type { ProgressEvent, TriageRequest, TriageResult } from '../types'

export class CloudTriageClient {
  constructor(private readonly apiUrl: string) {}

  async healthCheck(timeoutMs = 2500): Promise<boolean> {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeoutMs)
    try {
      const res = await fetch(joinUrl(this.apiUrl, '/health'), {
        method: 'GET',
        signal: controller.signal,
      })
      return res.ok
    } catch {
      return false
    } finally {
      clearTimeout(timer)
    }
  }

  async triage(
    request: TriageRequest,
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<TriageResult> {
    onProgress?.({
      type: 'step',
      id: 'cloud',
      name: 'Cloud Analyze',
      status: 'running',
      detail: 'Sending issue to RepoTrace API…',
    })

    const res = await fetch(joinUrl(this.apiUrl, '/v1/triage'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title: request.title,
        body: request.body || '',
        workspace: request.workspace,
        repo: request.repo || '',
        token: request.token,
        embed_model: request.embedModel,
        auto_index_history: request.autoIndexHistory ?? false,
        auto_train_routing: request.autoTrainRouting ?? false,
        only_steps: request.onlySteps,
      }),
    })

    if (!res.ok) {
      const text = await res.text()
      throw new Error(`Cloud Analyze failed (${res.status}): ${text.slice(0, 500)}`)
    }

    const result = (await res.json()) as TriageResult
    onProgress?.({
      type: 'step',
      id: 'cloud',
      name: 'Cloud Analyze',
      status: 'ok',
      detail: 'Cloud analysis complete',
    })
    return result
  }
}

function joinUrl(base: string, pathName: string): string {
  return `${base.replace(/\/+$/, '')}${pathName.startsWith('/') ? pathName : `/${pathName}`}`
}
