import * as fs from 'fs'
import * as path from 'path'
import * as vscode from 'vscode'

export class SlackService {
  constructor(private readonly getRepoTraceRoot: () => string) {}

  getWebhookUrl(): string | undefined {
    const configured = vscode.workspace
      .getConfiguration('repotrace')
      .get<string>('slackWebhookUrl')
      ?.trim()
    if (configured) {
      return configured
    }
    return this.readWebhookFromEnvFile()
  }

  notifyOnAnalyze(): boolean {
    return (
      vscode.workspace.getConfiguration('repotrace').get<boolean>('slackNotifyOnAnalyze') ??
      false
    )
  }

  async notify(text: string): Promise<boolean> {
    const webhook = this.getWebhookUrl()
    if (!webhook) {
      return false
    }
    const res = await fetch(webhook, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    })
    if (!res.ok) {
      const body = await res.text()
      throw new Error(`Slack webhook ${res.status}: ${body.slice(0, 200)}`)
    }
    return true
  }

  private readWebhookFromEnvFile(): string | undefined {
    try {
      const envPath = path.join(this.getRepoTraceRoot(), '.env')
      if (!fs.existsSync(envPath)) {
        return undefined
      }
      const text = fs.readFileSync(envPath, 'utf8')
      for (const rawLine of text.split(/\r?\n/)) {
        const line = rawLine.trim()
        if (!line || line.startsWith('#')) {
          continue
        }
        const match = line.match(/^(?:export\s+)?(SLACK_WEBHOOK_URL)\s*=\s*(.*)$/)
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
}
