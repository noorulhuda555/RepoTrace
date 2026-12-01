import type {
  ActivityItem,
  CodeHit,
  Collaborator,
  HistoryDetail,
  RecommendationReport,
  RepoIssue,
  TriageResult,
} from '../types'

export type ProductViewState = {
  repo: string
  issues: RepoIssue[]
  activeIssue?: RepoIssue
  analyzed: boolean
  skills: Array<{ name: string; score: number }>
  code: CodeHit[]
  collaborators: Collaborator[]
  history: HistoryDetail[]
  explanation?: RecommendationReport
  assignedLogin?: string
  activity: ActivityItem[]
}

export function getSeedState(): ProductViewState {
  return {
    repo: '',
    issues: [],
    activeIssue: undefined,
    analyzed: false,
    skills: [],
    code: [],
    collaborators: [],
    history: [],
    explanation: undefined,
    activity: [],
  }
}

export function mergeLiveData(
  base: ProductViewState,
  input: {
    repo?: string
    issues?: RepoIssue[]
    activeIssue?: RepoIssue
    result?: TriageResult
    collaboratorLogins?: Array<{ login: string; avatarUrl?: string; htmlUrl?: string }>
    assignedLogin?: string
    activity?: ActivityItem[]
  },
): ProductViewState {
  const has = <K extends string>(key: K): boolean =>
    Object.prototype.hasOwnProperty.call(input, key)
  const result = input.result
  const analyzed = result ? true : base.analyzed
  const skills = result?.skills?.skills?.length
    ? result.skills.skills.map((s) => ({
        name: s.name,
        score: Math.round((s.score || 0) * 100),
      }))
    : base.skills

  const code = result?.code?.results?.length
    ? result.code.results.map((hit) => ({
        ...hit,
        end_line:
          hit.end_line ??
          (hit.start_line ? hit.start_line + 22 : undefined),
      }))
    : base.code

  const history = result?.history?.results?.length
    ? result.history.results.map((item) => ({
        ...item,
        merged: item.merged,
        diff: [],
      }))
    : base.history
  const explanation = result?.recommendation || base.explanation

  const collaboratorProfiles = new Map(
    (input.collaboratorLogins || []).map((c) => [c.login.toLowerCase(), c]),
  )

  const routed = result?.routing?.developers || []
  const collaborators =
    routed.length > 0
      ? routed.map((dev, index) => {
          const profile =
            collaboratorProfiles.get(dev.login.toLowerCase()) ||
            base.collaborators.find((c) => c.login.toLowerCase() === dev.login.toLowerCase())
          return {
            login: dev.login,
            name:
              profile?.login
                ? capitalize(profile.login)
                : base.collaborators[index]?.name || capitalize(dev.login),
            avatarUrl: profile?.avatarUrl,
            htmlUrl: profile?.htmlUrl,
            match: dev.match,
            expertise: dev.expertise || base.collaborators[index]?.expertise || '',
            available: true,
            commits: dev.commits || base.collaborators[index]?.commits,
            prsMerged: dev.prs_merged || base.collaborators[index]?.prsMerged,
            assigned: input.assignedLogin === dev.login,
          }
        })
      : (input.collaboratorLogins || []).length > 0
        ? (input.collaboratorLogins || []).map((c) => ({
            login: c.login,
            name: capitalize(c.login),
            avatarUrl: c.avatarUrl,
            htmlUrl: c.htmlUrl,
            match: undefined,
            expertise: '',
            available: true,
            assigned: input.assignedLogin === c.login,
          }))
        : base.collaborators.map((c) => ({
            ...c,
            assigned: input.assignedLogin === c.login,
          }))

  return {
    repo: has('repo') ? input.repo || result?.repo || '' : result?.repo || base.repo,
    issues: has('issues') ? input.issues || [] : base.issues,
    activeIssue: has('activeIssue') ? input.activeIssue : base.activeIssue,
    analyzed,
    skills,
    code,
    collaborators,
    history,
    explanation,
    assignedLogin: has('assignedLogin') ? input.assignedLogin : base.assignedLogin,
    activity: has('activity') ? input.activity || [] : base.activity,
  }
}

export function addActivity(
  items: ActivityItem[],
  kind: ActivityItem['kind'],
  message: string,
): ActivityItem[] {
  return [
    {
      id: `${kind}-${Date.now()}`,
      kind,
      message,
      at: new Date().toLocaleTimeString(),
    },
    ...items,
  ].slice(0, 20)
}

function capitalize(text: string): string {
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : text
}
