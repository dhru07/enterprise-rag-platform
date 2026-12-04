(() => {
  const STORAGE_KEY = "ekp_console_session_v1";

  const state = {
    accessToken: null,
    refreshToken: null,
    user: null,
    orgs: [],
    activeOrgId: null,
    authMode: "login",
    qaMode: "ask",
    qaHistory: [],
    docs: [],
    selectedDocId: null,
    pollTimer: null,
    isQueryRunning: false,
  };

  const el = (id) => document.getElementById(id);

  function saveSession() {
    if (!state.accessToken) {
      localStorage.removeItem(STORAGE_KEY);
      return;
    }
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        accessToken: state.accessToken,
        refreshToken: state.refreshToken,
        activeOrgId: state.activeOrgId,
      })
    );
  }

  function loadSession() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      state.accessToken = parsed.accessToken || null;
      state.refreshToken = parsed.refreshToken || null;
      state.activeOrgId = parsed.activeOrgId || null;
    } catch {
      localStorage.removeItem(STORAGE_KEY);
    }
  }

  function showToast(message, type = "success") {
    const toast = el("global-toast");
    toast.textContent = message;
    toast.className = `alert ${type === "error" ? "alert-error" : "alert-success"}`;
    toast.classList.remove("hidden");
    setTimeout(() => toast.classList.add("hidden"), 4500);
  }

  async function apiFetch(path, options = {}, retry = true) {
    const headers = new Headers(options.headers || {});
    if (state.accessToken) {
      headers.set("Authorization", `Bearer ${state.accessToken}`);
    }
    if (state.activeOrgId && !headers.has("X-Organization-ID")) {
      headers.set("X-Organization-ID", state.activeOrgId);
    }

    const res = await fetch(path, { ...options, headers });
    if (res.status === 401 && retry && state.refreshToken) {
      const refreshed = await refreshTokens();
      if (refreshed) {
        return apiFetch(path, options, false);
      }
      signOut();
    }
    return res;
  }

  async function refreshTokens() {
    try {
      const res = await fetch("/auth/refresh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: state.refreshToken }),
      });
      if (!res.ok) return false;
      const data = await res.json();
      state.accessToken = data.access_token;
      state.refreshToken = data.refresh_token;
      saveSession();
      return true;
    } catch {
      return false;
    }
  }

  async function checkHealth() {
    const pill = el("health-pill");
    const label = el("health-label");
    try {
      const res = await fetch("/health/ready");
      const data = await res.json();
      pill.classList.remove("ready", "down");
      if (res.ok && data.status === "ready") {
        pill.classList.add("ready");
        label.textContent = "Ready";
      } else {
        pill.classList.add("down");
        label.textContent = "Degraded";
      }
    } catch {
      pill.classList.remove("ready");
      pill.classList.add("down");
      label.textContent = "Offline";
    }
  }

  function signOut() {
    state.accessToken = null;
    state.refreshToken = null;
    state.user = null;
    state.orgs = [];
    state.activeOrgId = null;
    state.qaHistory = [];
    state.selectedDocId = null;
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    saveSession();
    renderWorkspaceState();
  }

  function renderWorkspaceState() {
    const authenticated = Boolean(state.accessToken && state.user);
    el("auth-section").classList.toggle("hidden", authenticated);
    el("workspace-section").classList.toggle("hidden", !authenticated);
    el("tenant-bar").classList.toggle("hidden", !authenticated);
    el("user-bar").classList.toggle("hidden", !authenticated);

    if (!authenticated) return;

    el("user-email").textContent = state.user.email;
    el("nav-tab-admin").classList.toggle("hidden", !state.user.is_platform_admin);

    const orgSelect = el("org-select");
    orgSelect.innerHTML = "";
    if (state.orgs.length === 0) {
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.disabled = true;
      placeholder.selected = true;
      placeholder.textContent = "Select organization...";
      orgSelect.appendChild(placeholder);
    } else {
      state.orgs.forEach((org) => {
        const opt = document.createElement("option");
        opt.value = org.id;
        opt.textContent = `${org.name} (${org.slug})`;
        if (org.id === state.activeOrgId) opt.selected = true;
        orgSelect.appendChild(opt);
      });
    }

    const activeOrg = state.orgs.find((o) => o.id === state.activeOrgId);
    el("org-role-badge").textContent = activeOrg ? activeOrg.role || "member" : "none";
    el("no-org-banner").classList.toggle("hidden", Boolean(activeOrg));
    el("org-workspace-tabs").classList.toggle("hidden", !activeOrg);
    el("workspace-nav").classList.toggle(
      "hidden",
      !activeOrg && !state.user.is_platform_admin
    );
    if (activeOrg) {
      renderDocsList();
    }
  }

  async function bootstrapUser() {
    if (!state.accessToken) {
      renderWorkspaceState();
      return;
    }
    const meRes = await apiFetch("/auth/me");
    if (!meRes.ok) {
      signOut();
      return;
    }
    state.user = await meRes.json();

    const orgRes = await apiFetch("/organizations");
    if (orgRes.ok) {
      state.orgs = await orgRes.json();
      if (!state.activeOrgId || !state.orgs.some((o) => o.id === state.activeOrgId)) {
        state.activeOrgId = state.orgs[0]?.id || null;
      }
    }
    saveSession();
    renderWorkspaceState();
    if (state.activeOrgId) {
      await loadDocuments();
    }
    if (state.user.is_platform_admin) {
      await loadAdminPanel();
    }
  }

  async function handleAuthSubmit(evt) {
    evt.preventDefault();
    const email = el("auth-email").value.trim();
    const password = el("auth-password").value;
    const errBox = el("auth-error");
    const okBox = el("auth-success");
    const btn = el("auth-submit-btn");
    errBox.classList.add("hidden");
    okBox.classList.add("hidden");
    btn.disabled = true;

    try {
      if (state.authMode === "register") {
        const regRes = await fetch("/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password }),
        });
        if (!regRes.ok) {
          const err = await regRes.json().catch(() => ({}));
          errBox.textContent = err.detail || "Registration failed.";
          errBox.classList.remove("hidden");
          return;
        }
        okBox.textContent = "Account created. Signing in...";
        okBox.classList.remove("hidden");
      }

      const loginRes = await fetch("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      if (!loginRes.ok) {
        const err = await loginRes.json().catch(() => ({}));
        errBox.textContent = err.detail || "Invalid credentials.";
        errBox.classList.remove("hidden");
        return;
      }
      const tokens = await loginRes.json();
      state.accessToken = tokens.access_token;
      state.refreshToken = tokens.refresh_token;
      saveSession();
      await bootstrapUser();
    } finally {
      btn.disabled = false;
    }
  }

  function appendQaBubble(role, content, metaBadges = []) {
    const thread = el("qa-thread");
    const empty = thread.querySelector(".empty-state");
    if (empty) empty.remove();

    const box = document.createElement("div");
    box.className = `qa-message ${role}`;

    const meta = document.createElement("div");
    meta.className = "qa-message-meta";
    const who = document.createElement("strong");
    who.textContent = role === "user" ? "You" : "Assistant";
    meta.appendChild(who);

    metaBadges.forEach((b) => {
      const badge = document.createElement("span");
      badge.className = `badge ${b.tone || ""}`;
      badge.textContent = b.label;
      meta.appendChild(badge);
    });

    const body = document.createElement("div");
    body.className = "qa-answer-text";
    body.textContent = content;

    box.appendChild(meta);
    box.appendChild(body);
    thread.appendChild(box);
    thread.scrollTop = thread.scrollHeight;
  }

  function createThinkingBubble(isSearch) {
    const thread = el("qa-thread");
    const empty = thread.querySelector(".empty-state");
    if (empty) empty.remove();

    const box = document.createElement("div");
    box.className = "qa-message thinking";
    box.id = "qa-thinking-bubble";

    const row = document.createElement("div");
    row.className = "thinking-row";

    const spinner = document.createElement("span");
    spinner.className = "spinner";
    spinner.setAttribute("aria-hidden", "true");

    const statusText = document.createElement("span");
    const stages = isSearch
      ? [
          "Resolving document access filters...",
          "Running hybrid Qdrant + BM25 search...",
        ]
      : [
          "Checking tenant & document ACL permissions...",
          "Searching hybrid Qdrant + BM25 indexes...",
          "Reranking evidence with FlashRank...",
          "Synthesizing grounded response with citations...",
        ];

    const startedAt = performance.now();
    const updateLabel = () => {
      const elapsedSec = (performance.now() - startedAt) / 1000;
      const stageIdx = Math.min(stages.length - 1, Math.floor(elapsedSec / 1.1));
      statusText.textContent = `${stages[stageIdx]} (${elapsedSec.toFixed(1)}s)`;
    };
    updateLabel();
    const intervalId = setInterval(updateLabel, 200);

    row.appendChild(spinner);
    row.appendChild(statusText);
    box.appendChild(row);
    thread.appendChild(box);
    thread.scrollTop = thread.scrollHeight;

    // Show subtle loading skeleton in citations panel too.
    const citationsList = el("citations-list");
    el("citations-count").textContent = "loading...";
    citationsList.innerHTML = "";
    for (let i = 0; i < 2; i++) {
      const skel = document.createElement("div");
      skel.className = "skeleton-card";
      const l1 = document.createElement("div");
      l1.className = "skeleton-line short";
      const l2 = document.createElement("div");
      l2.className = "skeleton-line";
      skel.appendChild(l1);
      skel.appendChild(l2);
      citationsList.appendChild(skel);
    }

    return () => {
      clearInterval(intervalId);
      box.remove();
    };
  }

  function setQueryLoadingButton(loading, isSearch) {
    const btn = el("qa-submit-btn");
    btn.disabled = loading;
    btn.innerHTML = "";
    if (loading) {
      const spinner = document.createElement("span");
      spinner.className = "spinner";
      spinner.setAttribute("aria-hidden", "true");
      const label = document.createElement("span");
      label.textContent = isSearch ? "Searching..." : "Thinking...";
      btn.appendChild(spinner);
      btn.appendChild(label);
    } else {
      btn.textContent = isSearch ? "Search" : "Ask";
    }
  }

  function renderCitations(items, isSearch = false) {
    const list = el("citations-list");
    const count = el("citations-count");
    list.innerHTML = "";
    count.textContent = `${items.length} ${isSearch ? "hits" : "sources"}`;

    if (!items.length) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "No authorized supporting passages were returned.";
      list.appendChild(p);
      return;
    }

    items.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "citation-card";

      const head = document.createElement("div");
      head.className = "citation-header";
      const title = document.createElement("span");
      const labelIdx = item.citation_index || idx + 1;
      title.textContent = `[${labelIdx}] ${item.document_title}`;

      const score = document.createElement("span");
      const rawScore = isSearch ? item.score : item.relevance_score;
      score.className = "badge";
      score.textContent = Number(rawScore).toFixed(3);
      head.appendChild(title);
      head.appendChild(score);

      const meta = document.createElement("div");
      meta.className = "citation-meta";
      const pageInfo =
        item.page_start != null
          ? `pp. ${item.page_start}-${item.page_end ?? item.page_start}`
          : "text";
      const sec = item.section_title ? ` · ${item.section_title}` : "";
      meta.textContent = `${item.original_filename} (v${item.version_number}) · ${pageInfo}${sec}`;

      const excerpt = document.createElement("p");
      excerpt.className = "citation-excerpt";
      excerpt.textContent = isSearch ? item.content : item.excerpt;

      card.appendChild(head);
      card.appendChild(meta);
      card.appendChild(excerpt);
      list.appendChild(card);
    });
  }

  async function handleQaSubmit(evt) {
    evt.preventDefault();
    if (state.isQueryRunning) return;
    if (!state.activeOrgId) {
      showToast("Select or create an organization first.", "error");
      return;
    }
    const input = el("qa-input");
    const text = input.value.trim();
    if (!text) return;

    const isSearch = state.qaMode === "search";
    const topK = Number(el("qa-topk").value || 5);
    const fileType = el("qa-filetype").value;
    const includeHistorical = el("qa-historical").checked;
    const filters = {
      top_k: topK,
      include_historical: includeHistorical,
      file_types: fileType ? [fileType] : null,
    };

    state.isQueryRunning = true;
    input.disabled = true;
    setQueryLoadingButton(true, isSearch);
    appendQaBubble("user", text);
    input.value = "";
    const stopThinking = createThinkingBubble(isSearch);

    try {
      if (isSearch) {
        const res = await apiFetch("/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: text, ...filters }),
        });
        const data = await res.json().catch(() => ({}));
        stopThinking();
        if (!res.ok) {
          el("citations-list").innerHTML = "";
          el("citations-count").textContent = "0 hits";
          appendQaBubble("assistant", data.detail || "Search failed.", [
            { label: "error", tone: "danger" },
          ]);
          return;
        }
        appendQaBubble(
          "assistant",
          `Found ${data.total_hits} ranked hybrid chunk(s). Inspect sources on the right.`,
          [{ label: "hybrid search", tone: "success" }]
        );
        renderCitations(data.hits, true);
      } else {
        const useHistory = el("qa-use-history").checked;
        const payload = {
          question: text,
          history: useHistory ? state.qaHistory.slice(-6) : null,
          ...filters,
        };
        const res = await apiFetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json().catch(() => ({}));
        stopThinking();
        if (!res.ok) {
          el("citations-list").innerHTML = "";
          el("citations-count").textContent = "0 sources";
          appendQaBubble("assistant", data.detail || "Ask request failed.", [
            { label: "error", tone: "danger" },
          ]);
          return;
        }
        const badges = [
          {
            label: data.status,
            tone: data.answered ? "success" : "warn",
          },
        ];
        if (data.provider) {
          badges.push({
            label: data.used_fallback ? `${data.provider} fallback` : data.provider,
            tone: data.used_fallback ? "warn" : "provider",
          });
        }
        if (data.prompt_tokens != null || data.completion_tokens != null) {
          badges.push({
            label: `${(data.prompt_tokens || 0) + (data.completion_tokens || 0)} tok`,
          });
        }
        appendQaBubble("assistant", data.answer, badges);
        renderCitations(data.citations || [], false);

        state.qaHistory.push({ role: "user", content: text });
        state.qaHistory.push({ role: "assistant", content: data.answer });
      }
    } catch {
      stopThinking();
      el("citations-list").innerHTML = "";
      el("citations-count").textContent = "0 sources";
      appendQaBubble(
        "assistant",
        "Network error while contacting the server. Please try again.",
        [{ label: "error", tone: "danger" }]
      );
    } finally {
      state.isQueryRunning = false;
      input.disabled = false;
      setQueryLoadingButton(false, isSearch);
      input.focus();
    }
  }

  async function loadDocuments() {
    if (!state.activeOrgId) return;
    const res = await apiFetch("/documents");
    if (!res.ok) return;
    state.docs = await res.json();
    renderDocsList();
    if (state.selectedDocId) {
      await loadDocumentDetail(state.selectedDocId);
    }
  }

  function renderDocsList() {
    const container = el("docs-list");
    container.innerHTML = "";
    if (!state.docs.length) {
      const div = document.createElement("div");
      div.className = "empty-state";
      div.textContent = "No accessible documents yet.";
      container.appendChild(div);
      return;
    }

    state.docs.forEach((doc) => {
      const row = document.createElement("div");
      row.className = `list-item selectable ${doc.id === state.selectedDocId ? "selected" : ""}`;
      row.onclick = () => {
        state.selectedDocId = doc.id;
        renderDocsList();
        loadDocumentDetail(doc.id);
      };

      const info = document.createElement("div");
      const title = document.createElement("div");
      title.className = "item-title";
      title.textContent = doc.title;
      const meta = document.createElement("div");
      meta.className = "item-meta";
      meta.textContent = `${doc.visibility} · ${doc.status}`;
      info.appendChild(title);
      info.appendChild(meta);

      const badge = document.createElement("span");
      badge.className = `badge ${doc.visibility === "restricted" ? "warn" : "success"}`;
      badge.textContent = doc.visibility;

      row.appendChild(info);
      row.appendChild(badge);
      container.appendChild(row);
    });
  }

  async function loadDocumentDetail(docId) {
    const doc = state.docs.find((d) => d.id === docId);
    if (!doc) return;

    el("selected-doc-title").textContent = doc.title;
    el("doc-status-select").value = doc.status;
    el("doc-status-controls").classList.remove("hidden");
    el("doc-detail-empty").classList.add("hidden");
    el("doc-detail-body").classList.remove("hidden");
    el("acl-subpanel").classList.toggle("hidden", doc.visibility !== "restricted");

    const res = await apiFetch(`/documents/${docId}/versions`);
    const list = el("versions-list");
    list.innerHTML = "";
    if (!res.ok) return;
    const versions = await res.json();
    if (!versions.length) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "No versions uploaded yet.";
      list.appendChild(p);
      return;
    }

    versions.forEach((v) => {
      const row = document.createElement("div");
      row.className = "list-item";

      const info = document.createElement("div");
      const title = document.createElement("div");
      title.className = "item-title";
      title.textContent = `v${v.version_number} — ${v.original_filename}`;
      const meta = document.createElement("div");
      meta.className = "item-meta";
      meta.textContent = `processing: ${v.processing_status} · publication: ${v.publication_status}`;
      info.appendChild(title);
      info.appendChild(meta);

      const actions = document.createElement("div");
      actions.className = "version-actions";
      if (v.processing_status === "completed" && v.publication_status === "draft") {
        const pubBtn = document.createElement("button");
        pubBtn.type = "button";
        pubBtn.className = "btn btn-primary btn-sm";
        pubBtn.textContent = "Publish";
        pubBtn.onclick = () => transitionVersion(v.id, "publish");
        actions.appendChild(pubBtn);
      }
      if (v.publication_status === "published") {
        const wBtn = document.createElement("button");
        wBtn.type = "button";
        wBtn.className = "btn btn-secondary btn-sm";
        wBtn.textContent = "Withdraw";
        wBtn.onclick = () => transitionVersion(v.id, "withdraw");
        actions.appendChild(wBtn);
      }

      row.appendChild(info);
      row.appendChild(actions);
      list.appendChild(row);
    });
  }

  async function transitionVersion(versionId, action) {
    const res = await apiFetch(`/documents/versions/${versionId}/${action}`, {
      method: "POST",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.detail || `Failed to ${action} version.`, "error");
      return;
    }
    showToast(`Version ${action}ed.`);
    await loadDocumentDetail(state.selectedDocId);
  }

  async function pollJobStatus(jobId) {
    const box = el("upload-job-status");
    box.classList.remove("hidden");
    if (state.pollTimer) clearInterval(state.pollTimer);

    const check = async () => {
      const res = await apiFetch(`/documents/jobs/${jobId}`);
      if (!res.ok) return;
      const job = await res.json();
      box.textContent = `Job ${job.id.slice(0, 8)}: ${job.status} (attempts: ${job.attempts})`;
      if (job.status === "completed" || job.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        if (state.selectedDocId) await loadDocumentDetail(state.selectedDocId);
      }
    };
    await check();
    state.pollTimer = setInterval(check, 2000);
  }

  async function loadAdminPanel() {
    if (!state.user?.is_platform_admin) return;
    const [statsRes, jobsRes, auditRes] = await Promise.all([
      apiFetch("/admin/stats"),
      apiFetch("/admin/jobs?limit=25"),
      apiFetch("/admin/audit-logs?limit=25"),
    ]);

    if (statsRes.ok) {
      const s = await statsRes.json();
      const grid = el("admin-stats-grid");
      grid.innerHTML = "";
      [
        ["Organizations", s.organizations_count],
        ["Users", s.users_count],
        ["Documents", s.documents_count],
        ["Versions", s.document_versions_count],
        ["Failed Jobs", s.failed_jobs_count],
      ].forEach(([label, val]) => {
        const card = document.createElement("div");
        card.className = "stat-card";
        const v = document.createElement("div");
        v.className = "stat-value";
        v.textContent = String(val);
        const l = document.createElement("div");
        l.className = "stat-label";
        l.textContent = label;
        card.appendChild(v);
        card.appendChild(l);
        grid.appendChild(card);
      });
    }

    if (jobsRes.ok) {
      const jobs = await jobsRes.json();
      const container = el("admin-jobs-list");
      container.innerHTML = "";
      jobs.forEach((j) => {
        const row = document.createElement("div");
        row.className = "list-item";
        const left = document.createElement("div");
        const title = document.createElement("div");
        title.className = "item-title";
        title.textContent = `${j.id.slice(0, 8)} · ${j.status}`;
        const meta = document.createElement("div");
        meta.className = "item-meta";
        meta.textContent = `attempts=${j.attempts}${j.error_message ? ` · ${j.error_message}` : ""}`;
        left.appendChild(title);
        left.appendChild(meta);
        row.appendChild(left);
        container.appendChild(row);
      });
    }

    if (auditRes.ok) {
      const logs = await auditRes.json();
      const container = el("admin-audit-list");
      container.innerHTML = "";
      logs.forEach((entry) => {
        const row = document.createElement("div");
        row.className = "list-item";
        const left = document.createElement("div");
        const title = document.createElement("div");
        title.className = "item-title";
        title.textContent = `${entry.action} (${entry.outcome})`;
        const meta = document.createElement("div");
        meta.className = "item-meta";
        meta.textContent = `${entry.created_at} · ${JSON.stringify(entry.details)}`;
        left.appendChild(title);
        left.appendChild(meta);
        row.appendChild(left);
        container.appendChild(row);
      });
    }
  }

  function wireEvents() {
    document.querySelectorAll("[data-auth-mode]").forEach((btn) => {
      btn.onclick = () => {
        state.authMode = btn.dataset.authMode;
        document.querySelectorAll("[data-auth-mode]").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        el("auth-submit-btn").textContent =
          state.authMode === "register" ? "Create Account & Sign In" : "Sign In";
      };
    });

    el("auth-form").onsubmit = handleAuthSubmit;
    el("btn-logout").onclick = signOut;

    el("org-select").onchange = async (e) => {
      state.activeOrgId = e.target.value;
      state.selectedDocId = null;
      state.qaHistory = [];
      saveSession();
      renderWorkspaceState();
      await loadDocuments();
    };

    el("btn-new-org").onclick = () => el("new-org-panel").classList.remove("hidden");
    el("btn-first-org").onclick = () => el("new-org-panel").classList.remove("hidden");
    el("btn-close-new-org").onclick = () => el("new-org-panel").classList.add("hidden");

    let slugManuallyEdited = false;
    el("org-slug-input").oninput = () => {
      slugManuallyEdited = el("org-slug-input").value.trim().length > 0;
    };
    el("org-name-input").oninput = () => {
      if (slugManuallyEdited) return;
      const slug = el("org-name-input")
        .value.toLowerCase()
        .trim()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "");
      el("org-slug-input").value = slug;
    };

    el("new-org-form").onsubmit = async (e) => {
      e.preventDefault();
      const name = el("org-name-input").value.trim();
      const slug = el("org-slug-input").value.trim().toLowerCase();
      const res = await apiFetch("/organizations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, slug }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showToast(data.detail || "Could not create organization.", "error");
        return;
      }
      el("new-org-panel").classList.add("hidden");
      el("new-org-form").reset();
      slugManuallyEdited = false;
      state.activeOrgId = data.id;
      saveSession();
      showToast(`Created ${data.name}.`);
      await bootstrapUser();
    };

    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.onclick = () => {
        const target = btn.dataset.tab;
        document.querySelectorAll("[data-tab]").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        document.querySelectorAll(".tab-pane").forEach((pane) =>
          pane.classList.toggle("hidden", pane.id !== `tab-${target}`)
        );
        if (target === "admin") loadAdminPanel();
      };
    });

    document.querySelectorAll("[data-qa-mode]").forEach((btn) => {
      btn.onclick = () => {
        if (state.isQueryRunning) return;
        state.qaMode = btn.dataset.qaMode;
        const isSearch = state.qaMode === "search";
        document.querySelectorAll("[data-qa-mode]").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        el("qa-submit-btn").textContent = isSearch ? "Search" : "Ask";
        el("qa-input").placeholder = isSearch
          ? "Search indexed chunks by keywords or semantic meaning..."
          : "Ask a policy, compliance, or engineering question...";
        const emptyState = el("qa-empty-state");
        if (emptyState) {
          emptyState.textContent = isSearch
            ? "Run hybrid dense + BM25 search across your authorized documents."
            : "Ask a question across your authorized documents. Answers cite verified passages or explicitly refuse when evidence is missing.";
        }
        el("qa-history-toggle-wrap").classList.toggle("hidden", isSearch);
      };
    });

    el("qa-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!state.isQueryRunning) {
          el("qa-form").requestSubmit();
        }
      }
    });

    el("qa-form").onsubmit = handleQaSubmit;
    el("btn-clear-thread").onclick = () => {
      if (state.isQueryRunning) return;
      state.qaHistory = [];
      const isSearch = state.qaMode === "search";
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.id = "qa-empty-state";
      empty.textContent = isSearch
        ? "Run hybrid dense + BM25 search across your authorized documents."
        : "Ask a question across your authorized documents. Answers cite verified passages or explicitly refuse when evidence is missing.";
      const thread = el("qa-thread");
      thread.innerHTML = "";
      thread.appendChild(empty);
      el("citations-list").innerHTML = "";
      el("citations-count").textContent = "0 sources";
    };

    el("btn-refresh-docs").onclick = loadDocuments;
    el("create-doc-form").onsubmit = async (e) => {
      e.preventDefault();
      if (!state.activeOrgId) {
        showToast("Select an organization first.", "error");
        return;
      }
      const title = el("doc-title-input").value.trim();
      const visibility = el("doc-visibility-select").value;
      const res = await apiFetch("/documents", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, visibility }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showToast(data.detail || "Could not create document.", "error");
        return;
      }
      el("create-doc-form").reset();
      state.selectedDocId = data.id;
      showToast(`Created "${data.title}".`);
      await loadDocuments();
    };

    el("btn-update-doc-status").onclick = async () => {
      if (!state.selectedDocId) return;
      const newStatus = el("doc-status-select").value;
      const res = await apiFetch(`/documents/${state.selectedDocId}/status`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: newStatus }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showToast(data.detail || "Failed to update status.", "error");
        return;
      }
      showToast(`Document status updated to ${data.status}.`);
      await loadDocuments();
    };

    el("upload-version-form").onsubmit = async (e) => {
      e.preventDefault();
      if (!state.selectedDocId) return;
      const fileInput = el("upload-file-input");
      const file = fileInput.files?.[0];
      if (!file) return;

      const asyncIngest = el("upload-async-checkbox").checked;
      const formData = new FormData();
      formData.append("file", file);
      const uploadBtn = el("upload-submit-btn");
      uploadBtn.disabled = true;
      uploadBtn.textContent = "Uploading...";

      try {
        const res = await apiFetch(
          `/documents/${state.selectedDocId}/versions?async_ingest=${asyncIngest}`,
          { method: "POST", body: formData }
        );
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          showToast(data.detail || "Upload failed.", "error");
          return;
        }
        fileInput.value = "";
        showToast(
          asyncIngest
            ? `Uploaded v${data.version.version_number} (queued in Celery).`
            : `Ingested v${data.version.version_number}.`
        );
        await loadDocumentDetail(state.selectedDocId);
        if (asyncIngest && data.job?.id) {
          await pollJobStatus(data.job.id);
        }
      } finally {
        uploadBtn.disabled = false;
        uploadBtn.textContent = "Upload";
      }
    };

    el("grant-acl-form").onsubmit = async (e) => {
      e.preventDefault();
      if (!state.selectedDocId) return;
      const role = el("acl-role-select").value;
      const permission = el("acl-perm-select").value;
      const res = await apiFetch(`/documents/${state.selectedDocId}/permissions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role, permission }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showToast(data.detail || "ACL grant failed.", "error");
        return;
      }
      showToast(`Granted ${permission} to ${role}.`);
    };

    el("btn-revoke-role").onclick = async () => {
      if (!state.selectedDocId) return;
      const role = el("acl-role-select").value;
      const res = await apiFetch(
        `/documents/${state.selectedDocId}/permissions?role=${encodeURIComponent(role)}`,
        { method: "DELETE" }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showToast(data.detail || "ACL revoke failed.", "error");
        return;
      }
      showToast(`Revoked permission for ${role}: ${data.revoked}.`);
    };

    el("btn-refresh-admin").onclick = loadAdminPanel;
  }

  loadSession();
  wireEvents();
  checkHealth();
  setInterval(checkHealth, 30000);
  bootstrapUser();
})();
