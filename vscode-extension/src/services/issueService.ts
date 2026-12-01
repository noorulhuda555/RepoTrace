import * as vscode from 'vscode'

export type IssueDraft = {
  title: string
  body: string
}

/**
 * Best-effort issue text from the active editor or an input box.
 */
export class IssueService {
  async promptIssue(): Promise<IssueDraft | undefined> {
    const editor = vscode.window.activeTextEditor
    const selection = editor?.document.getText(editor.selection)?.trim()
    const fileText = editor?.document.getText()?.trim()

    let seed = selection || ''
    if (!seed && fileText && fileText.length < 4000) {
      seed = fileText
    }

    const title = await vscode.window.showInputBox({
      title: 'RepoTrace — Issue title',
      prompt: 'Short title for the issue to triage',
      value: seed ? seed.split('\n')[0].slice(0, 120) : '',
      ignoreFocusOut: true,
    })
    if (title === undefined) {
      return undefined
    }

    const body = await vscode.window.showInputBox({
      title: 'RepoTrace — Issue body',
      prompt: 'Optional description / stack trace',
      value: seed && seed !== title ? seed : '',
      ignoreFocusOut: true,
    })
    if (body === undefined) {
      return undefined
    }

    if (!title.trim() && !body.trim()) {
      vscode.window.showWarningMessage('RepoTrace needs a title or body.')
      return undefined
    }

    return { title: title.trim() || 'Untitled issue', body: body.trim() }
  }
}
