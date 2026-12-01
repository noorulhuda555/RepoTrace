export type StepStatus = {
  id: string
  name: string
  status: 'pending' | 'running' | 'ok' | 'skipped' | 'error'
  detail?: string
  ms?: number
}

export type SkillScore = {
  id?: string
  name: string
  kind?: string
  score: number
}

export type CodeHit = {
  path: string
  start_line?: number
  end_line?: number
  name?: string
  score?: number
  role?: string
  kind?: string
  snippet?: string
  reason?: string
}

export type HistoricalHit = {
  id: string
  title: string
  similarity: number
  author?: string
  summary?: string
  url?: string
  kind?: string
  merged?: string
}

export type DeveloperHit = {
  login: string
  match: number
  expertise?: string
  commits?: number
  prs_merged?: number
  available?: boolean
  avatarUrl?: string
}

export type RepoIssue = {
  number: number
  title: string
  body: string
  state?: string
  htmlUrl?: string
  user?: string
  labels?: string[]
  comments?: number
  updatedAt?: string
}

export type Collaborator = {
  login: string
  name?: string
  avatarUrl?: string
  htmlUrl?: string
  match?: number
  expertise?: string
  available: boolean
  commits?: number
  prsMerged?: number
  assigned?: boolean
}

export type HistoryDetail = HistoricalHit & {
  merged?: string
  diff?: Array<{
    kind: 'add' | 'remove' | 'context'
    text: string
  }>
}

export type ActivityItem = {
  id: string
  message: string
  at: string
  kind: 'assign' | 'unassign' | 'analyze' | 'open'
}

export type XaiWeight = {
  label: string
  percent: number
}

export type RecommendationReport = {
  recommendation?: string
  explanation?: string
  priority?: string
  xai_weights?: XaiWeight[]
  action_items?: string[]
  highlights?: {
    skills?: string[]
    languages?: string[]
    files?: { path: string; line: number; score: number; name?: string; role?: string }[]
    historical?: HistoricalHit[]
    assignee?: { login: string; match: number; expertise?: string } | null
  }
}

export type TriageResult = {
  title: string
  body: string
  repo: string
  workspace: string
  steps: StepStatus[]
  understanding?: Record<string, unknown>
  skills?: {
    summary?: string
    languages?: SkillScore[]
    skills?: SkillScore[]
    primary_language?: string
    primary_skill?: string
  }
  code?: {
    results?: CodeHit[]
    layers?: Record<string, unknown>
  }
  history?: {
    results?: HistoricalHit[]
  }
  routing?: {
    developers?: DeveloperHit[]
    issue_key?: string
  }
  recommendation?: RecommendationReport
  errors?: string[]
}

export type ProductSeed = {
  repo: string
  activeIssue: RepoIssue
  issues: RepoIssue[]
  skills: Array<{ name: string; score: number }>
  code: CodeHit[]
  collaborators: Collaborator[]
  history: HistoryDetail[]
}

export type ProgressEvent = {
  type: 'step'
  id: string
  name: string
  status: StepStatus['status']
  detail?: string
  ms?: number
}

export type TriageRequest = {
  title: string
  body?: string
  workspace: string
  repo?: string
  token?: string
  embedModel?: string
  autoIndexHistory?: boolean
  autoTrainRouting?: boolean
  /** Subset of: understand,skills,code,history,routing,explain */
  onlySteps?: string[]
}
