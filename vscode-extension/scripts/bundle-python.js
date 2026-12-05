/**
 * Copy orchestrator modules + requirements into vscode-extension/python
 * so Marketplace installs can one-click bootstrap local Analyze.
 */
const fs = require('fs')
const path = require('path')

const extensionRoot = path.resolve(__dirname, '..')
const monoRoot = path.resolve(extensionRoot, '..')
const destRoot = path.join(extensionRoot, 'python')

const MODULES = [
  'AI_Orchestrator',
  'AI_Recommendation',
  'AI_issue_understanding',
  'CodeIntelligence',
  'Historical_Knowledge',
  'Issue_Routing',
  'Skill_classification',
]

function shouldSkip(name) {
  return (
    name === '__pycache__' ||
    name === '.venv' ||
    name === 'node_modules' ||
    name.endsWith('.pyc') ||
    name.endsWith('.vsix')
  )
}

function copyDir(src, dest) {
  fs.mkdirSync(dest, { recursive: true })
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (shouldSkip(entry.name)) continue
    const from = path.join(src, entry.name)
    const to = path.join(dest, entry.name)
    if (entry.isDirectory()) copyDir(from, to)
    else fs.copyFileSync(from, to)
  }
}

function rimraf(target) {
  if (!fs.existsSync(target)) return
  fs.rmSync(target, { recursive: true, force: true })
}

rimraf(destRoot)
fs.mkdirSync(destRoot, { recursive: true })

for (const mod of MODULES) {
  const src = path.join(monoRoot, mod)
  if (!fs.existsSync(src)) {
    console.warn(`[bundle-python] missing module: ${mod}`)
    continue
  }
  console.log(`[bundle-python] copying ${mod}`)
  copyDir(src, path.join(destRoot, mod))
}

const requirementsSrc = path.join(monoRoot, 'requirements.txt')
if (fs.existsSync(requirementsSrc)) {
  fs.copyFileSync(requirementsSrc, path.join(destRoot, 'requirements.txt'))
}

fs.writeFileSync(
  path.join(destRoot, 'README.md'),
  '# Bundled RepoTrace Python modules\n\nUsed by one-click local Analyze setup.\n',
  'utf8',
)

console.log(`[bundle-python] done -> ${destRoot}`)
