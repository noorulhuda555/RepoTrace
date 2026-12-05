;(function () {
  const vscode = acquireVsCodeApi()
  const statusEl = document.getElementById('status')
  const ariaLive = document.getElementById('aria-live')
  const signedIn = document.getElementById('auth-signed-in')
  const authUser = document.getElementById('auth-user')
  const authRepo = document.getElementById('auth-repo')
  const authWorkspace = document.getElementById('auth-workspace')
  const authHelp = document.getElementById('auth-help')
  const issuesEmpty = document.getElementById('issues-empty')
  const issuesList = document.getElementById('issues-list')
  const activeIssueEl = document.getElementById('active-issue')
  const issuesDrawerEl = document.getElementById('issues-drawer')
  const skillsListEl = document.getElementById('skills-list')
  const codeListEl = document.getElementById('code-list')
  const collabListEl = document.getElementById('collab-list')
  const historyListEl = document.getElementById('history-list')
  const explanationCardEl = document.getElementById('explanation-card')
  const activityListEl = document.getElementById('activity-list')
  const analyzeBackendLabel = document.getElementById('analyze-backend-label')
  const analyzeBackendDetail = document.getElementById('analyze-backend-detail')
  const btnSetupLocal = document.getElementById('btn-setup-local')
  let showAllActivity = false

  function setStatus(message, isError) {
    statusEl.textContent = message
    statusEl.className = isError ? 'status error' : 'status'
    ariaLive.textContent = message
  }

  function setBusy(busy) {
    document.querySelectorAll('button').forEach((button) => {
      button.disabled = !!busy
    })
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
  }

  function pill(text) {
    return `<span class="pill">${escapeHtml(text)}</span>`
  }

  function renderActiveIssue(issue, assignedLogin) {
    if (!issue) {
      activeIssueEl.innerHTML = '<p class="muted">No active issue.</p>'
      return
    }
    const labels = (issue.labels || []).map((label) => pill(label)).join('')
    activeIssueEl.innerHTML = `
      <div class="issue-topline">
        <div class="issue-id">#${issue.number}</div>
        <div class="issue-updated">${escapeHtml(issue.updatedAt || '')}</div>
      </div>
      <div class="issue-title-large">${escapeHtml(issue.title || '')}</div>
      <div class="issue-meta">${labels}</div>
      <p class="issue-body">${escapeHtml(issue.body || '')}</p>
      <div class="issue-foot">
        <span class="muted">Comments: ${issue.comments || 0}</span>
        <span class="assignment-state">${assignedLogin ? `Assigned to ${escapeHtml(assignedLogin)}` : 'Unassigned'}</span>
      </div>`
  }

  function renderIssues(issues, activeIssue) {
    issuesList.innerHTML = ''
    if (!issues.length) {
      issuesEmpty.classList.remove('hidden')
      return
    }
    issuesEmpty.classList.add('hidden')
    issues.forEach((issue) => {
      const li = document.createElement('li')
      li.className = activeIssue && issue.number === activeIssue.number ? 'selected' : ''
      li.innerHTML = `
        <button class="issue-btn" type="button" aria-label="Open issue #${issue.number}">
          <div class="issue-top">
            <strong>#${issue.number}</strong>
            <span class="muted">${escapeHtml(issue.updatedAt || '')}</span>
          </div>
          <div class="issue-title">${escapeHtml(issue.title || '')}</div>
          <div class="issue-meta">${(issue.labels || []).map((label) => pill(label)).join('')}</div>
        </button>`
      li.querySelector('button').addEventListener('click', () => {
        vscode.postMessage({ type: 'selectIssue', number: issue.number })
      })
      issuesList.appendChild(li)
    })
  }

  function renderSkills(skills, analyzed) {
    if (!(skills || []).length) {
      skillsListEl.innerHTML = analyzed
        ? '<span class="muted">No skill signals were returned for this issue.</span>'
        : '<span class="muted">Analyze this issue to predict required skills.</span>'
      return
    }
    skillsListEl.innerHTML = (skills || [])
      .map(
        (skill) => `<span class="skill-pill">${escapeHtml(skill.name)} <strong>${skill.score}%</strong></span>`,
      )
      .join('')
  }

  function renderCode(code, analyzed) {
    codeListEl.innerHTML = ''
    if (!(code || []).length) {
      codeListEl.innerHTML = analyzed
        ? '<li class="muted">No strong code match was returned for this issue.</li>'
        : '<li class="muted">Analyze this issue to locate matching code.</li>'
      return
    }
    ;(code || []).forEach((hit, index) => {
      const li = document.createElement('li')
      li.innerHTML = `
        <button class="code-hit" type="button" aria-label="Open ${escapeHtml(hit.path)} lines ${hit.start_line || 1} to ${hit.end_line || hit.start_line || 1}">
          <div class="code-main">
            <strong>${escapeHtml((hit.path || '').split('/').pop() || hit.path || '')}</strong>
            <span class="match-chip">${Math.round((hit.score || 0) * 100)}% Match</span>
          </div>
          <div class="muted mono">${escapeHtml(hit.path || '')} (${hit.start_line || 1}-${hit.end_line || hit.start_line || 1})</div>
        </button>`
      li.querySelector('button').addEventListener('click', () => {
        vscode.postMessage({ type: 'openCode', index })
      })
      codeListEl.appendChild(li)
    })
  }

  function renderCollaborators(collaborators, assignedLogin, analyzed) {
    collabListEl.innerHTML = ''
    if (!(collaborators || []).length) {
      collabListEl.innerHTML = analyzed
        ? '<li class="muted">No collaborator score was returned for this issue.</li>'
        : '<li class="muted">Analyze this issue to rank collaborators.</li>'
      return
    }
    ;(collaborators || []).forEach((person) => {
      const li = document.createElement('li')
      const assigned = assignedLogin && assignedLogin === person.login
      const hasMatch = typeof person.match === 'number' && person.match > 0
      li.innerHTML = `
        <div class="collab-card">
          <div class="avatar">${escapeHtml((person.name || person.login || '?').slice(0, 2).toUpperCase())}</div>
          <div class="collab-copy">
            <div class="collab-top">
              <strong>${escapeHtml(person.name || person.login)}</strong>
              <span class="muted">${hasMatch ? `${person.match}% Match` : analyzed ? 'No score from analysis' : 'Analyze this issue'}</span>
            </div>
            <div class="muted">${escapeHtml(person.expertise || (hasMatch ? '' : analyzed ? 'Routing could not infer a strong collaborator match.' : 'Routing uses issue history and contributor profiles after analysis.'))}</div>
            <div class="muted">${person.available ? 'Available' : 'Busy'}${person.commits ? ` · ${person.commits} commits` : ''}</div>
          </div>
          <div class="collab-actions">
            ${assigned ? '<span class="assigned-badge">Assigned</span>' : ''}
            <button class="btn ${assigned ? 'assign-btn assigned' : 'primary assign-btn'}" type="button" aria-label="${assigned ? `Undo assignment for ${escapeHtml(person.login)}` : `Assign ${escapeHtml(person.login)}`}">
              ${assigned ? '✓ Assigned (Undo)' : 'Assign'}
            </button>
          </div>
        </div>`
      li.querySelector('button').addEventListener('click', () => {
        vscode.postMessage({ type: assigned ? 'unassign' : 'assign', login: person.login })
      })
      collabListEl.appendChild(li)
    })
  }

  function renderHistory(history, analyzed) {
    historyListEl.innerHTML = ''
    if (!(history || []).length) {
      historyListEl.innerHTML = analyzed
        ? '<li class="muted">No issue like this was found before.</li>'
        : '<li class="muted">Analyze this issue to search historical resolutions.</li>'
      return
    }
    ;(history || []).forEach((item) => {
      const li = document.createElement('li')
      li.innerHTML = `
        <button class="history-item" type="button" aria-label="Open historical resolution ${escapeHtml(item.id)}">
          <div class="history-title">${escapeHtml(item.id)}: ${escapeHtml(item.title)}</div>
          <div class="history-meta"><strong>${item.similarity}% similarity</strong> <span class="muted">${escapeHtml(item.author || '')} · ${escapeHtml(item.merged || '')}</span></div>
        </button>`
      li.querySelector('button').addEventListener('click', () => {
        vscode.postMessage({ type: 'openHistory', id: item.id })
      })
      historyListEl.appendChild(li)
    })
  }

  function renderExplanation(explanation, analyzed) {
    if (!explanation || (!explanation.recommendation && !explanation.explanation)) {
      explanationCardEl.innerHTML =
        analyzed
          ? '<span class="muted">No AI explanation was returned for this issue.</span>'
          : '<span class="muted">Run Analyze &amp; Refine to generate an explanation.</span>'
      return
    }
    const recommendation = explanation.recommendation
      ? `<div class="explain-title">${escapeHtml(explanation.recommendation)}</div>`
      : ''
    const priority = explanation.priority
      ? `<div class="muted">Priority: ${escapeHtml(explanation.priority)}</div>`
      : ''
    const detail = explanation.explanation
      ? `<p>${escapeHtml(explanation.explanation).replace(/\\n\\n/g, '</p><p>')}</p>`
      : ''
    const actions = (explanation.action_items || []).length
      ? `<ul>${explanation.action_items.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul>`
      : ''
    explanationCardEl.innerHTML = `${recommendation}${priority}${detail}${actions}`
  }

  function renderActivity(activity) {
    activityListEl.innerHTML = ''
    const entries = showAllActivity ? activity || [] : (activity || []).slice(0, 4)
    ;entries.forEach((item) => {
      const li = document.createElement('li')
      li.innerHTML = `<span class="muted">${escapeHtml(item.at || '')}</span> ${escapeHtml(item.message || '')}`
      activityListEl.appendChild(li)
    })
    const toggle = document.getElementById('btn-toggle-activity')
    toggle.textContent = (activity || []).length > 4 ? (showAllActivity ? 'Show recent' : 'Show more') : 'Recent only'
    toggle.disabled = (activity || []).length <= 4
  }

  function renderAnalyzeBackend(backend) {
    const info = backend || {
      label: 'Unknown',
      detail: 'Analyze engine status unavailable.',
      mode: 'setup_required',
    }
    analyzeBackendLabel.textContent = info.label || 'Unknown'
    analyzeBackendDetail.textContent = info.detail || ''
    btnSetupLocal.classList.toggle('hidden', info.mode === 'cloud' || info.mode === 'local')
  }

  function renderState(state) {
    const user = state && state.user
    const product = (state && state.product) || {}
    if (user && user.login) {
      signedIn.classList.remove('hidden')
      authUser.textContent = user.login
      authHelp.textContent = 'Authenticated GitHub requests are active.'
    } else {
      signedIn.classList.add('hidden')
      authHelp.textContent = 'Uses RepoTrace/.env token when present. Connect GitHub if you hit rate limits.'
    }
    authRepo.textContent = (state && state.repo) || 'not detected'
    authWorkspace.textContent = (state && state.workspace) || '—'
    renderAnalyzeBackend(state && state.analyzeBackend)

    renderActiveIssue(product.activeIssue, product.assignedLogin)
    renderIssues(product.issues || [], product.activeIssue)
    renderSkills(product.skills || [], product.analyzed)
    renderCode(product.code || [], product.analyzed)
    renderCollaborators(product.collaborators || [], product.assignedLogin, product.analyzed)
    renderHistory(product.history || [], product.analyzed)
    renderExplanation(product.explanation, product.analyzed)
    renderActivity(product.activity || [])
  }

  document.getElementById('btn-signin').addEventListener('click', () => {
    vscode.postMessage({ type: 'signIn' })
  })
  document.getElementById('btn-signout').addEventListener('click', () => {
    vscode.postMessage({ type: 'signOut' })
  })
  document.getElementById('btn-connect-repo').addEventListener('click', () => {
    vscode.postMessage({ type: 'connectRepo' })
  })
  document.getElementById('btn-setup-local').addEventListener('click', () => {
    setBusy(true)
    setStatus('Setting up local Analyze runtime…')
    vscode.postMessage({ type: 'setupLocal' })
  })
  document.getElementById('btn-refresh').addEventListener('click', () => {
    setStatus('Refreshing…')
    vscode.postMessage({ type: 'refresh' })
  })
  document.getElementById('btn-toggle-issues').addEventListener('click', () => {
    issuesDrawerEl.classList.toggle('hidden')
  })
  document.getElementById('btn-toggle-activity').addEventListener('click', () => {
    showAllActivity = !showAllActivity
    const current = vscode.getState() || {}
    renderActivity((current.product && current.product.activity) || [])
  })
  document.getElementById('btn-analyze').addEventListener('click', () => {
    setBusy(true)
    setStatus('Running RepoTrace analysis…')
    vscode.postMessage({ type: 'analyze' })
  })

  window.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'r') {
      event.preventDefault()
      setStatus('Refreshing…')
      vscode.postMessage({ type: 'refresh' })
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'enter') {
      event.preventDefault()
      document.getElementById('btn-analyze').click()
    }
  })

  window.addEventListener('message', (event) => {
    const msg = event.data || {}
    if (msg.type === 'state') {
      vscode.setState(msg.payload || {})
      renderState(msg.payload || {})
      setBusy(false)
    } else if (msg.type === 'progress') {
      const payload = msg.payload || {}
      setStatus(`Running: ${payload.name || payload.id || 'step'}…`)
    } else if (msg.type === 'error') {
      setBusy(false)
      setStatus((msg.payload && msg.payload.message) || 'Error', true)
    } else if (msg.type === 'status') {
      setBusy(false)
      setStatus((msg.payload && msg.payload.message) || '')
    }
  })

  vscode.postMessage({ type: 'ready' })
})()
