import { spawn } from 'child_process'
import * as fs from 'fs'
import * as path from 'path'
import * as vscode from 'vscode'
import type { LocalRuntimePaths } from '../api/localClient'

const READY_MARKER = 'ready.json'

export type AnalyzeBackendStatus = {
  mode: 'cloud' | 'local' | 'setup_required'
  label: string
  detail: string
  localReady: boolean
  cloudConfigured: boolean
  cloudHealthy?: boolean
}

export class RuntimeBootstrap {
  constructor(
    private readonly context: vscode.ExtensionContext,
    private readonly extensionPath: string,
    private readonly output: vscode.OutputChannel,
  ) {}

  getRuntimeRoot(): string {
    return path.join(this.context.globalStorageUri.fsPath, 'runtime')
  }

  getBundledPythonRoot(): string {
    return path.join(this.extensionPath, 'python')
  }

  getManagedPython(): string {
    const win = path.join(this.getRuntimeRoot(), '.venv', 'Scripts', 'python.exe')
    if (fs.existsSync(win)) {
      return win
    }
    return path.join(this.getRuntimeRoot(), '.venv', 'bin', 'python')
  }

  isLocalReady(): boolean {
    const marker = path.join(this.getRuntimeRoot(), READY_MARKER)
    if (!fs.existsSync(marker)) {
      return false
    }
    if (!fs.existsSync(this.getManagedPython())) {
      return false
    }
    const modules = path.join(this.getModuleRoot(), 'AI_Orchestrator', '__main__.py')
    return fs.existsSync(modules)
  }

  getModuleRoot(): string {
    const synced = path.join(this.getRuntimeRoot(), 'modules')
    if (fs.existsSync(path.join(synced, 'AI_Orchestrator', '__main__.py'))) {
      return synced
    }
    return this.getBundledPythonRoot()
  }

  getLocalRuntimePaths(overrides?: {
    pythonPath?: string
    repoRoot?: string
  }): LocalRuntimePaths | undefined {
    const configuredPython = overrides?.pythonPath?.trim()
    const configuredRoot = overrides?.repoRoot?.trim()
    if (
      configuredRoot &&
      fs.existsSync(path.join(configuredRoot, 'AI_Orchestrator', '__main__.py'))
    ) {
      const python =
        configuredPython && configuredPython !== 'python' && fs.existsSync(configuredPython)
          ? configuredPython
          : this.preferVenvPython(configuredRoot) || configuredPython || 'python'
      return {
        pythonPath: python,
        moduleRoot: configuredRoot,
        cwd: configuredRoot,
      }
    }

    if (this.isLocalReady()) {
      return {
        pythonPath: this.getManagedPython(),
        moduleRoot: this.getModuleRoot(),
        cwd: this.getRuntimeRoot(),
      }
    }

    // Dev convenience: monorepo next to vscode-extension/
    const sibling = path.resolve(this.extensionPath, '..')
    if (fs.existsSync(path.join(sibling, 'AI_Orchestrator', '__main__.py'))) {
      return {
        pythonPath:
          (configuredPython && configuredPython !== 'python' && fs.existsSync(configuredPython)
            ? configuredPython
            : this.preferVenvPython(sibling)) || 'python',
        moduleRoot: sibling,
        cwd: sibling,
      }
    }

    return undefined
  }

  async ensureReady(onProgress?: (message: string) => void): Promise<LocalRuntimePaths> {
    const existing = this.getLocalRuntimePaths()
    if (existing && this.isLocalReady()) {
      return existing
    }

    const bundled = this.getBundledPythonRoot()
    if (!fs.existsSync(path.join(bundled, 'AI_Orchestrator', '__main__.py'))) {
      throw new Error(
        'This RepoTrace install is missing bundled Python modules. Reinstall the extension or set repotrace.apiUrl for cloud Analyze.',
      )
    }

    const runtimeRoot = this.getRuntimeRoot()
    fs.mkdirSync(runtimeRoot, { recursive: true })
    onProgress?.('Preparing local Analyze runtime…')
    this.output.appendLine('[RepoTrace] Starting one-click local Analyze setup')

    const basePython = await this.findSystemPython()
    onProgress?.(`Using Python: ${basePython}`)
    this.output.appendLine(`[RepoTrace] Base Python: ${basePython}`)

    const venvPython = this.getManagedPython()
    if (!fs.existsSync(venvPython)) {
      onProgress?.('Creating managed virtual environment…')
      await this.run(basePython, ['-m', 'venv', path.join(runtimeRoot, '.venv')], runtimeRoot)
    }

    const modulesDest = path.join(runtimeRoot, 'modules')
    onProgress?.('Syncing RepoTrace analysis modules…')
    await this.syncModules(bundled, modulesDest)

    const requirements = path.join(bundled, 'requirements.txt')
    if (fs.existsSync(requirements)) {
      onProgress?.('Installing Python dependencies (first run can take several minutes)…')
      await this.run(
        venvPython,
        ['-m', 'pip', 'install', '--upgrade', 'pip'],
        runtimeRoot,
      )
      await this.run(
        venvPython,
        ['-m', 'pip', 'install', '-r', requirements],
        runtimeRoot,
      )
    }

    onProgress?.('Verifying AI_Orchestrator…')
    await this.run(
      venvPython,
      ['-c', 'import AI_Orchestrator; print("ok")'],
      runtimeRoot,
      {
        PYTHONPATH: modulesDest,
      },
    )

    fs.writeFileSync(
      path.join(runtimeRoot, READY_MARKER),
      JSON.stringify({ readyAt: new Date().toISOString(), modulesDest }, null, 2),
      'utf8',
    )
    onProgress?.('Local Analyze runtime ready.')
    this.output.appendLine('[RepoTrace] Local Analyze runtime ready')

    return {
      pythonPath: venvPython,
      moduleRoot: modulesDest,
      cwd: runtimeRoot,
    }
  }

  private preferVenvPython(root: string): string | undefined {
    const win = path.join(root, '.venv', 'Scripts', 'python.exe')
    if (fs.existsSync(win)) {
      return win
    }
    const unix = path.join(root, '.venv', 'bin', 'python')
    if (fs.existsSync(unix)) {
      return unix
    }
    return undefined
  }

  private async findSystemPython(): Promise<string> {
    const configured = vscode.workspace
      .getConfiguration('repotrace')
      .get<string>('pythonPath')
      ?.trim()
    if (configured && configured !== 'python' && fs.existsSync(configured)) {
      return configured
    }

    const candidates =
      process.platform === 'win32'
        ? ['py', 'python', 'python3']
        : ['python3', 'python']

    for (const cmd of candidates) {
      try {
        const versionArgs = cmd === 'py' ? ['-3', '--version'] : ['--version']
        await this.run(cmd, versionArgs, this.getRuntimeRoot())
        return cmd === 'py' ? 'py' : cmd
      } catch {
        // try next
      }
    }
    throw new Error(
      'Python 3 was not found on PATH. Install Python 3.11+ and retry "Set up local Analyze".',
    )
  }

  private async syncModules(src: string, dest: string): Promise<void> {
    fs.mkdirSync(dest, { recursive: true })
    const entries = fs.readdirSync(src, { withFileTypes: true })
    for (const entry of entries) {
      if (entry.name === '__pycache__' || entry.name === '.venv') {
        continue
      }
      const from = path.join(src, entry.name)
      const to = path.join(dest, entry.name)
      if (entry.isDirectory()) {
        copyDir(from, to)
      } else {
        fs.copyFileSync(from, to)
      }
    }
  }

  private run(
    command: string,
    args: string[],
    cwd: string,
    extraEnv?: NodeJS.ProcessEnv,
  ): Promise<void> {
    const finalArgs = command === 'py' && args[0] !== '-3' ? ['-3', ...args] : args
    return new Promise((resolve, reject) => {
      const child = spawn(command, finalArgs, {
        cwd,
        env: { ...process.env, ...extraEnv },
        windowsHide: true,
        shell: process.platform === 'win32' && command === 'py',
      })
      let stderr = ''
      child.stdout.on('data', (chunk: Buffer) => {
        this.output.append(chunk.toString('utf8'))
      })
      child.stderr.on('data', (chunk: Buffer) => {
        const text = chunk.toString('utf8')
        stderr += text
        this.output.append(text)
      })
      child.on('error', (err) => reject(err))
      child.on('close', (code) => {
        if (code === 0) {
          resolve()
        } else {
          reject(new Error(`${command} ${finalArgs.join(' ')} failed (${code}): ${stderr.slice(-800)}`))
        }
      })
    })
  }
}

function copyDir(src: string, dest: string): void {
  fs.mkdirSync(dest, { recursive: true })
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (entry.name === '__pycache__') {
      continue
    }
    const from = path.join(src, entry.name)
    const to = path.join(dest, entry.name)
    if (entry.isDirectory()) {
      copyDir(from, to)
    } else {
      fs.copyFileSync(from, to)
    }
  }
}
