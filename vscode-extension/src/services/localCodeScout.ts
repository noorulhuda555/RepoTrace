import * as fs from 'fs'
import * as path from 'path'
import type { CodeHit } from '../types'

const SOURCE_EXTENSIONS = new Set([
  '.cpp',
  '.cc',
  '.cxx',
  '.c',
  '.h',
  '.hpp',
  '.hh',
  '.py',
  '.js',
  '.jsx',
  '.ts',
  '.tsx',
  '.java',
  '.kt',
  '.cs',
  '.go',
  '.rs',
  '.rb',
  '.php',
  '.swift',
])

const SKIP_DIRS = new Set([
  '.git',
  'node_modules',
  '.venv',
  'venv',
  'dist',
  'build',
  'out',
  '__pycache__',
  '.repotrace_rag',
  '.repotrace_routing',
])

/** Lightweight local code localization against the opened workspace only. */
export function scoutWorkspaceCode(
  folder: string,
  title: string,
  body: string,
  topK = 8,
): CodeHit[] {
  const query = `${title}\n${body}`.toLowerCase()
  const tokens = tokenize(query)
  if (!tokens.length) {
    return []
  }

  const files = listSourceFiles(folder, 4000)
  const scored: Array<CodeHit & { _score: number }> = []

  for (const filePath of files) {
    let content = ''
    try {
      content = fs.readFileSync(filePath, 'utf8').slice(0, 80_000)
    } catch {
      continue
    }
    const lower = content.toLowerCase()
    let hits = 0
    for (const token of tokens) {
      if (lower.includes(token) || path.basename(filePath).toLowerCase().includes(token)) {
        hits += 1
      }
    }
    if (hits <= 0) {
      continue
    }
    const dens = hits / tokens.length
    const line = bestLine(content, tokens)
    scored.push({
      path: path.relative(folder, filePath).replace(/\\/g, '/'),
      start_line: line,
      end_line: Math.min(line + 40, content.split(/\r?\n/).length),
      score: dens,
      _score: dens,
    })
  }

  return scored
    .sort((a, b) => b._score - a._score)
    .slice(0, topK)
    .map(({ _score, ...hit }) => hit)
}

function tokenize(text: string): string[] {
  const stop = new Set([
    'the',
    'and',
    'for',
    'with',
    'this',
    'that',
    'from',
    'into',
    'missing',
    'add',
    'issue',
    'fix',
    'bug',
    'error',
    'please',
    'should',
    'would',
    'could',
  ])
  return Array.from(
    new Set(
      text
        .toLowerCase()
        .split(/[^a-z0-9_+#./]+/)
        .map((t) => t.trim())
        .filter((t) => t.length >= 3 && !stop.has(t)),
    ),
  ).slice(0, 40)
}

function listSourceFiles(root: string, budget: number): string[] {
  const out: string[] = []
  const stack = [root]
  let seen = 0
  while (stack.length && seen < budget && out.length < 500) {
    const current = stack.pop()!
    let entries: fs.Dirent[]
    try {
      entries = fs.readdirSync(current, { withFileTypes: true })
    } catch {
      continue
    }
    for (const entry of entries) {
      if (SKIP_DIRS.has(entry.name)) {
        continue
      }
      const full = path.join(current, entry.name)
      seen += 1
      if (entry.isDirectory()) {
        stack.push(full)
      } else if (SOURCE_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) {
        out.push(full)
      }
      if (seen >= budget) {
        break
      }
    }
  }
  return out
}

function bestLine(content: string, tokens: string[]): number {
  const lines = content.split(/\r?\n/)
  let bestIdx = 1
  let bestScore = -1
  for (let i = 0; i < lines.length; i++) {
    const lower = lines[i].toLowerCase()
    let score = 0
    for (const token of tokens) {
      if (lower.includes(token)) {
        score += 1
      }
    }
    if (score > bestScore) {
      bestScore = score
      bestIdx = i + 1
    }
  }
  return bestIdx
}
