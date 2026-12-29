const state = {
  catalog: null,
  experiments: [],
  experimentFixtures: [],
  selectedFixtureKey: null,
  searchTerm: "",
  view: "overview",
  lifecycleActionPending: null,
  lifecycleActionFeedback: null,
};

const SCORELINE_DISPLAY_THRESHOLD = 0.05;
const EXPERIMENT_AUTO_REFRESH_MS = 60_000;

const viewDefinitions = {
  overview: {
    eyebrow: "PREDICTION ARCHIVE",
    title: "比赛中心",
  },
  fixtures: {
    eyebrow: "PREDICTION ARCHIVE",
    title: "预测档案",
    workspaceEyebrow: "FIXTURES",
    workspaceTitle: "比赛档案",
  },
  lifecycle: {
    eyebrow: "PREDICTION LIFECYCLE",
    title: "验收状态",
    workspaceEyebrow: "VERIFICATION QUEUE",
    workspaceTitle: "待验收比赛",
  },
  experiments: {
    eyebrow: "MODEL COMPARISON",
    title: "\u6a21\u578b\u5bf9\u7167",
    workspaceEyebrow: "MODEL COMPARISON",
    workspaceTitle: "\u5b9e\u9a8c\u6a21\u578b\u5bf9\u7167",
  },
};

const statusLabels = {
  waiting_for_ft90_results: "待录入 FT90 赛果",
  ready_for_evaluation: "可验收",
  waiting_for_official_training_update: "等待训练更新",
  closed_loop_verified: "闭环已核验",
};

const lifecycleStages = [
  {
    status: "waiting_for_ft90_results",
    title: "待录入赛果",
    description: "赛后写入 90 分钟含补时的正式赛果。",
  },
  {
    status: "ready_for_evaluation",
    title: "待执行验收",
    description: "赛果齐备后，运行预测档案验收。",
  },
  {
    status: "waiting_for_official_training_update",
    title: "等待训练更新",
    description: "等待经核验的官方数据进入下一轮训练。",
  },
  {
    status: "closed_loop_verified",
    title: "闭环已核验",
    description: "预测与赛果已归档，可供监控报告使用。",
  },
];

const lifecycleActionLabels = {
  archive_missing_ft90_results: "录入赛后 FT90 结果",
  evaluate_prediction_archive: "运行预测档案验收",
  prepare_next_pre_match_snapshot: "准备下一场赛前预测快照",
  run_monitor_performance: "更新模型表现监控报告",
};

const lifecycleActionDefinitions = {
  reconcile_pending_results: {
    endpoint: "/api/actions/reconcile-pending-results",
    label: "\u6279\u91cf\u9a8c\u6536\u8d5b\u679c",
  },
  verify_training_updates: {
    endpoint: "/api/actions/verify-training-updates",
    label: "\u6838\u9a8c\u8bad\u7ec3\u66f4\u65b0",
  },
};

const elements = {
  appShell: document.querySelector(".app-shell"),
  navItems: document.querySelectorAll("[data-view]"),
  viewSections: document.querySelectorAll("[data-view-section]"),
  pageEyebrow: document.querySelector("#page-eyebrow"),
  pageTitle: document.querySelector("#page-title"),
  workspaceEyebrow: document.querySelector("#workspace-eyebrow"),
  workspaceTitle: document.querySelector("#workspace-title"),
  connectionStatus: document.querySelector("#connection-status"),
  competition: document.querySelector("#competition-filter"),
  lifecycle: document.querySelector("#lifecycle-filter"),
  search: document.querySelector("#team-search"),
  refresh: document.querySelector("#refresh-button"),
  competitionCount: document.querySelector("#competition-count"),
  snapshotCount: document.querySelector("#snapshot-count"),
  pendingCount: document.querySelector("#pending-count"),
  verifiedCount: document.querySelector("#verified-count"),
  fixtureCount: document.querySelector("#fixture-count"),
  fixtureList: document.querySelector("#fixture-list"),
  detailPanel: document.querySelector("#detail-panel"),
  lifecycleBoard: document.querySelector("#lifecycle-board"),
  experimentBoard: document.querySelector("#experiment-board"),
  pointerTrailCanvas: document.querySelector(".pointer-trail-canvas"),
};

function requestedView() {
  const view = window.location.hash.slice(1);
  return Object.hasOwn(viewDefinitions, view) ? view : "overview";
}

function setView(view, updateHash = true) {
  const nextView = Object.hasOwn(viewDefinitions, view) ? view : "overview";
  const definition = viewDefinitions[nextView];
  state.view = nextView;
  elements.appShell.dataset.view = nextView;
  elements.navItems.forEach((item) => {
    const isActive = item.dataset.view === nextView;
    if (item.classList.contains("nav-item")) {
      item.classList.toggle("nav-item-active", isActive);
      item.setAttribute("aria-current", isActive ? "page" : "false");
    }
  });
  elements.viewSections.forEach((section) => {
    const views = section.dataset.viewSection.split(" ");
    section.classList.toggle("view-hidden", !views.includes(nextView));
  });
  elements.pageEyebrow.textContent = definition.eyebrow;
  elements.pageTitle.textContent = definition.title;
  elements.workspaceEyebrow.textContent = definition.workspaceEyebrow ?? "FIXTURES";
  elements.workspaceTitle.textContent = definition.workspaceTitle ?? "比赛档案";
  if (nextView === "experiments" && state.catalog) {
    void loadCatalog();
  }
  if (updateHash && window.location.hash !== `#${nextView}`) {
    window.history.replaceState(null, "", `#${nextView}`);
  }
}

const pointerGlowEnabled = window.matchMedia(
  "(min-width: 881px) and (hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)",
).matches;
let pointerGlowFrame = 0;
let pointerGlowPosition = null;
let pointerTrailFrame = 0;
let pointerTrailLastTimestamp = 0;
let pointerTrailLastPoint = null;
const TRAIL_SAMPLE_LIFETIME = 440;
const TRAIL_MAX_SAMPLES = 22;
const TRAIL_MAX_PARTICLES = 48;
const pointerTrailSamples = [];
const pointerTrailParticles = [];
const pointerTrailContext = elements.pointerTrailCanvas?.getContext("2d") ?? null;

function paintPointerGlow() {
  pointerGlowFrame = 0;
  if (!pointerGlowPosition) {
    return;
  }
  elements.appShell.style.setProperty("--pointer-x", `${pointerGlowPosition.x}px`);
  elements.appShell.style.setProperty("--pointer-y", `${pointerGlowPosition.y}px`);
}

function resizePointerTrailCanvas() {
  if (!elements.pointerTrailCanvas || !pointerTrailContext) {
    return;
  }
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  elements.pointerTrailCanvas.width = Math.ceil(window.innerWidth * scale);
  elements.pointerTrailCanvas.height = Math.ceil(window.innerHeight * scale);
  pointerTrailContext.setTransform(scale, 0, 0, scale, 0, 0);
}

function emitPointerTrail(x, y, timestamp) {
  const previous = pointerTrailLastPoint;
  pointerTrailLastPoint = { x, y, timestamp };
  pointerTrailSamples.push({ x, y, timestamp });
  pointerTrailSamples.splice(0, Math.max(0, pointerTrailSamples.length - TRAIL_MAX_SAMPLES));
  if (!previous) {
    return;
  }
  const distance = Math.hypot(x - previous.x, y - previous.y);
  const elapsed = Math.max(timestamp - previous.timestamp, 1);
  if (distance < 2 && elapsed < 24) {
    if (pointerTrailSamples.length > 1 && !pointerTrailFrame) {
      pointerTrailFrame = window.requestAnimationFrame(animatePointerTrail);
    }
    return;
  }
  const count = Math.max(1, Math.min(4, Math.ceil(distance / 14)));
  const velocityX = ((x - previous.x) / elapsed) * 1000;
  const velocityY = ((y - previous.y) / elapsed) * 1000;
  for (let index = 0; index < count; index += 1) {
    const progress = (index + 1) / count;
    const jitter = 2.6;
    const ttl = 360 + Math.random() * 260;
    pointerTrailParticles.push({
      x: previous.x + (x - previous.x) * progress + (Math.random() - 0.5) * jitter,
      y: previous.y + (y - previous.y) * progress + (Math.random() - 0.5) * jitter,
      vx: velocityX * (0.04 + Math.random() * 0.045),
      vy: velocityY * (0.04 + Math.random() * 0.045),
      radius: 0.9 + Math.random() * 1.9,
      alpha: 0.22 + Math.random() * 0.24,
      ttl,
      life: ttl,
      hue: Math.random() > 0.62 ? "244, 231, 184" : "232, 198, 76",
    });
  }
  pointerTrailParticles.splice(0, Math.max(0, pointerTrailParticles.length - TRAIL_MAX_PARTICLES));
  if (!pointerTrailFrame) {
    pointerTrailFrame = window.requestAnimationFrame(animatePointerTrail);
  }
}

function drawPointerTrailRibbon(timestamp) {
  while (
    pointerTrailSamples.length &&
    timestamp - pointerTrailSamples[0].timestamp > TRAIL_SAMPLE_LIFETIME
  ) {
    pointerTrailSamples.shift();
  }
  if (!pointerTrailContext || pointerTrailSamples.length < 2) {
    return;
  }
  const lastIndex = pointerTrailSamples.length - 1;
  pointerTrailContext.save();
  pointerTrailContext.lineCap = "round";
  for (let index = 1; index <= lastIndex; index += 1) {
    const previous = pointerTrailSamples[index - 1];
    const current = pointerTrailSamples[index];
    const age = Math.max(0, 1 - (timestamp - current.timestamp) / TRAIL_SAMPLE_LIFETIME);
    const progress = index / lastIndex;
    const intensity = age * progress;
    pointerTrailContext.beginPath();
    pointerTrailContext.moveTo(previous.x, previous.y);
    pointerTrailContext.lineTo(current.x, current.y);
    pointerTrailContext.lineWidth = 0.75 + progress * 3.1;
    pointerTrailContext.strokeStyle = `rgba(232, 198, 76, ${0.05 + intensity * 0.22})`;
    pointerTrailContext.stroke();
    pointerTrailContext.beginPath();
    pointerTrailContext.moveTo(previous.x, previous.y);
    pointerTrailContext.lineTo(current.x, current.y);
    pointerTrailContext.lineWidth = 0.45 + progress * 0.85;
    pointerTrailContext.strokeStyle = `rgba(244, 231, 184, ${0.04 + intensity * 0.42})`;
    pointerTrailContext.stroke();
  }
  const head = pointerTrailSamples[lastIndex];
  const headHalo = pointerTrailContext.createRadialGradient(head.x, head.y, 0, head.x, head.y, 18);
  headHalo.addColorStop(0, "rgba(253, 243, 204, 0.34)");
  headHalo.addColorStop(0.26, "rgba(238, 207, 107, 0.15)");
  headHalo.addColorStop(1, "rgba(232, 198, 76, 0)");
  pointerTrailContext.beginPath();
  pointerTrailContext.arc(head.x, head.y, 18, 0, Math.PI * 2);
  pointerTrailContext.fillStyle = headHalo;
  pointerTrailContext.fill();
  pointerTrailContext.beginPath();
  pointerTrailContext.arc(head.x, head.y, 2.2, 0, Math.PI * 2);
  pointerTrailContext.fillStyle = "rgba(253, 243, 204, 0.8)";
  pointerTrailContext.fill();
  pointerTrailContext.restore();
}

function animatePointerTrail(timestamp) {
  pointerTrailFrame = 0;
  if (!pointerTrailContext || !elements.pointerTrailCanvas) {
    return;
  }
  const elapsed = pointerTrailLastTimestamp ? Math.min(timestamp - pointerTrailLastTimestamp, 48) : 16;
  pointerTrailLastTimestamp = timestamp;
  pointerTrailContext.clearRect(0, 0, window.innerWidth, window.innerHeight);
  pointerTrailContext.save();
  pointerTrailContext.globalCompositeOperation = "lighter";
  drawPointerTrailRibbon(timestamp);
  for (let index = pointerTrailParticles.length - 1; index >= 0; index -= 1) {
    const particle = pointerTrailParticles[index];
    particle.life -= elapsed;
    if (particle.life <= 0) {
      pointerTrailParticles.splice(index, 1);
      continue;
    }
    particle.x += (particle.vx * elapsed) / 1000;
    particle.y += (particle.vy * elapsed) / 1000;
    particle.vx *= 0.94;
    particle.vy *= 0.94;
    const visibility = (particle.life / particle.ttl) ** 1.5;
    const tailLength = Math.max(5, Math.hypot(particle.vx, particle.vy) * 0.065);
    const direction = Math.atan2(particle.vy, particle.vx);
    pointerTrailContext.beginPath();
    pointerTrailContext.moveTo(
      particle.x - Math.cos(direction) * tailLength,
      particle.y - Math.sin(direction) * tailLength,
    );
    pointerTrailContext.lineTo(particle.x, particle.y);
    pointerTrailContext.lineCap = "round";
    pointerTrailContext.lineWidth = Math.max(0.7, particle.radius * visibility);
    pointerTrailContext.strokeStyle = `rgba(${particle.hue}, ${particle.alpha * visibility})`;
    pointerTrailContext.stroke();
    pointerTrailContext.beginPath();
    pointerTrailContext.arc(particle.x, particle.y, particle.radius * visibility, 0, Math.PI * 2);
    pointerTrailContext.fillStyle = `rgba(${particle.hue}, ${particle.alpha * visibility})`;
    pointerTrailContext.fill();
  }
  pointerTrailContext.restore();
  if (pointerTrailParticles.length || pointerTrailSamples.length) {
    pointerTrailFrame = window.requestAnimationFrame(animatePointerTrail);
  }
}

if (pointerGlowEnabled) {
  resizePointerTrailCanvas();
  window.addEventListener("resize", resizePointerTrailCanvas, { passive: true });
  window.addEventListener(
    "pointermove",
    (event) => {
      if (event.pointerType !== "mouse") {
        return;
      }
      pointerGlowPosition = { x: event.clientX, y: event.clientY };
      if (!pointerGlowFrame) {
        pointerGlowFrame = window.requestAnimationFrame(paintPointerGlow);
      }
      emitPointerTrail(event.clientX, event.clientY, performance.now());
    },
    { passive: true },
  );
}

function percent(value) {
  return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "-";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function lifecycleLabel(status) {
  return statusLabels[status] ?? "状态待同步";
}

function statusClass(status) {
  return status ? `status-${status}` : "";
}

function teamName(fixture, side) {
  return fixture.fixture[`${side}_display`] ?? fixture.fixture[side] ?? "-";
}

function fixtureMatchesSearch(fixture) {
  const search = state.searchTerm.trim().toLocaleLowerCase("zh-CN");
  if (!search) {
    return true;
  }
  return [
    fixture.fixture.team_a,
    fixture.fixture.team_b,
    fixture.fixture.team_a_display,
    fixture.fixture.team_b_display,
    fixture.competition_id,
  ]
    .filter(Boolean)
    .some((value) => value.toLocaleLowerCase("zh-CN").includes(search));
}

function visibleFixtures() {
  return (state.catalog?.fixtures ?? []).filter(fixtureMatchesSearch);
}

function renderSummary() {
  const competitions = state.catalog?.competitions ?? [];
  const fixtures = state.catalog?.fixtures ?? [];
  const snapshots = competitions.reduce(
    (total, competition) => total + (competition.record_type_counts.prediction_snapshot ?? 0),
    0,
  );
  const pending = fixtures.filter(
    (fixture) => fixture.lifecycle.status === "waiting_for_ft90_results",
  ).length;
  const verified = fixtures.filter(
    (fixture) => fixture.lifecycle.status === "closed_loop_verified",
  ).length;
  elements.competitionCount.textContent = String(competitions.length);
  elements.snapshotCount.textContent = String(snapshots);
  elements.pendingCount.textContent = String(pending);
  elements.verifiedCount.textContent = String(verified);
}

function lifecyclePriority(status) {
  return lifecycleStages.findIndex((stage) => stage.status === status);
}

function lifecycleActionLabel(nextAction, status) {
  if (nextAction && lifecycleActionLabels[nextAction]) {
    return lifecycleActionLabels[nextAction];
  }
  return lifecycleStages.find((stage) => stage.status === status)?.description ?? "等待状态同步";
}

function lifecycleBulkActionButtons(fixtures) {
  const isPending = state.lifecycleActionPending !== null;
  const resultCount = fixtures.filter(
    (fixture) => fixture.lifecycle.status === "waiting_for_ft90_results",
  ).length;
  const trainingUpdateCount = fixtures.filter(
    (fixture) => fixture.lifecycle.status === "waiting_for_official_training_update",
  ).length;
  const resultPending = isPending && state.lifecycleActionPending === "reconcile_pending_results";
  const trainingPending = isPending && state.lifecycleActionPending === "verify_training_updates";
  const resultLabel = resultPending ? "\u5904\u7406\u4e2d..." : "\u6279\u91cf\u9a8c\u6536";
  const trainingLabel = trainingPending ? "\u5904\u7406\u4e2d..." : `\u6279\u91cf\u6838\u9a8c\u8bad\u7ec3\u66f4\u65b0 (${trainingUpdateCount})`;
  return `
    <div class="lifecycle-bulk-actions" aria-label="\u6279\u91cf\u751f\u547d\u5468\u671f\u64cd\u4f5c">
      <button class="lifecycle-action-button lifecycle-bulk-action-button" type="button" title="\u4f7f\u7528 K1 \u5b98\u65b9\u8d5b\u679c\u4e0e\u5df4\u7532 ESPN \u5168\u91cf\u8d5b\u679c\u5206\u522b\u6279\u91cf\u9a8c\u6536" data-lifecycle-action="reconcile_pending_results" ${isPending || resultCount === 0 ? "disabled" : ""}>${escapeHtml(resultLabel)}</button>
      <button class="lifecycle-action-button lifecycle-bulk-action-button" type="button" data-lifecycle-action="verify_training_updates" ${isPending || trainingUpdateCount === 0 ? "disabled" : ""}>${escapeHtml(trainingLabel)}</button>
    </div>`;
}

function lifecycleFeedbackMarkup() {
  if (!state.lifecycleActionFeedback) {
    return "";
  }
  const tone = state.lifecycleActionFeedback.isError ? "lifecycle-action-feedback-error" : "";
  return `<p class="lifecycle-action-feedback ${tone}" role="status">${escapeHtml(state.lifecycleActionFeedback.text)}</p>`;
}

function renderLifecycleBoard() {
  const fixtures = state.catalog?.fixtures ?? [];
  const cards = lifecycleStages
    .map((stage) => {
      const count = fixtures.filter((fixture) => fixture.lifecycle.status === stage.status).length;
      return `
        <article class="lifecycle-stage lifecycle-stage-${escapeHtml(stage.status)}">
          <p>${escapeHtml(stage.title)}</p>
          <strong>${count}</strong>
          <span>${escapeHtml(stage.description)}</span>
        </article>`;
    })
    .join("");
  const actionable = fixtures
    .filter((fixture) => fixture.lifecycle.status !== "closed_loop_verified")
    .sort((left, right) => lifecyclePriority(left.lifecycle.status) - lifecyclePriority(right.lifecycle.status));
  const queue = actionable.length ? actionable : fixtures;
  const queueHeading = actionable.length ? "需要处理" : "最近核验";
  const rows = queue.length
    ? queue
        .map((fixture) => {
          const action = lifecycleActionLabel(fixture.lifecycle.next_action, fixture.lifecycle.status);
          return `
            <article class="lifecycle-row">
              <div>
                <span class="status-badge ${statusClass(fixture.lifecycle.status)}">${escapeHtml(lifecycleLabel(fixture.lifecycle.status))}</span>
                <strong>${escapeHtml(teamName(fixture, "team_a"))} <span class="versus">VS</span> ${escapeHtml(teamName(fixture, "team_b"))}</strong>
                <p>${escapeHtml(fixture.fixture.kickoff_utc)}</p>
              </div>
              <p class="lifecycle-next-action">${escapeHtml(action)}</p>
            </article>`;
        })
        .join("")
    : '<p class="empty-state">当前没有可验收的预测档案。</p>';
  elements.lifecycleBoard.innerHTML = `
    <div class="lifecycle-stage-grid">${cards}</div>
    ${lifecycleBulkActionButtons(fixtures)}
    ${lifecycleFeedbackMarkup()}
    <div class="lifecycle-queue">
      <div class="lifecycle-queue-heading"><p>${queueHeading}</p><span>${queue.length} 场</span></div>
      <div class="lifecycle-row-list">${rows}</div>
    </div>`;
}

function experimentFixture(prediction, field) {
  return {
    fixture_key: prediction.fixture_key,
    fixture: prediction.fixture ?? {},
    prediction: prediction[field] ?? {},
  };
}

function experimentResultMarkup(fixtureKey) {
  const fixture = state.experimentFixtures.find((item) => item.fixture_key === fixtureKey);
  const result = fixture?.result_archive;
  const hasFinalScore = [result?.ft_a, result?.ft_b].every(
    (score) => Number.isInteger(score) && score >= 0,
  );
  if (!hasFinalScore) {
    return '<span class="experiment-pending-score">&#x5F85;&#x5F00;&#x8D5B;</span>';
  }
  return `
    <span class="experiment-final-score">
      <small>&#x6700;&#x7EC8;&#x6BD4;&#x5206;</small>
      <b>${result.ft_a} - ${result.ft_b}</b>
    </span>`;
}

function experimentScorelineMarkup(fixture) {
  const displayed = scorelines(fixture);
  return displayed
    .map(
      (scoreline) => `
        <span class="experiment-scoreline-chip">
          <b>${escapeHtml(scoreline.score)}</b><small>${percent(scoreline.probability)}</small>
        </span>`,
    )
    .join("") || '<span class="empty-state">&#x6CA1;&#x6709; >= 5% &#x7684;&#x6BD4;&#x5206;</span>';
}

function experimentModelMarkup(title, fixture, variant) {
  const probabilities = visibleScorelineResultProbabilities(fixture) ?? {};
  const expectedGoals = expectedTotalGoals(fixture);
  const totalGoals = totalGoalProbabilities(fixture);
  return `
    <section class="experiment-model experiment-model-${variant}">
      <p class="experiment-model-title">${title}</p>
      <div class="experiment-result-grid visible-scoreline-result-probabilities" title="&#x4EC5;&#x4F7F;&#x7528;&#x5C55;&#x793A;&#x7684; >= 5% &#x7CBE;&#x786E;&#x6BD4;&#x5206;&#x5F52;&#x4E00;">
        <span>&#x4E3B;<b>${percent(probabilities.team_a_win)}</b></span>
        <span>&#x5E73;<b>${percent(probabilities.draw)}</b></span>
        <span>&#x5BA2;<b>${percent(probabilities.team_b_win)}</b></span>
      </div>
      <div class="experiment-total-goals">
        <span>&#x9884;&#x671F;&#x603B;&#x8FDB;&#x7403; <b>${typeof expectedGoals === "number" ? expectedGoals.toFixed(2) : "-"}</b></span>
        <span>3+ <b>${percent(totalGoals.threePlus)}</b></span>
        <span>4+ <b>${percent(totalGoals.fourPlus)}</b></span>
      </div>
      <div class="experiment-scoreline-list">${experimentScorelineMarkup(fixture)}</div>
    </section>`;
}

function renderExperimentComparisons() {
  if (!elements.experimentBoard) {
    return;
  }
  const experiments = state.experiments ?? [];
  if (!experiments.length) {
    elements.experimentBoard.innerHTML = '<p class="empty-state">&#x5F53;&#x524D;&#x6CA1;&#x6709;&#x53EF;&#x5C55;&#x793A;&#x7684;&#x5B9E;&#x9A8C;&#x5FEB;&#x7167;&#x3002;</p>';
    return;
  }
  elements.experimentBoard.innerHTML = experiments
    .map((experiment) => {
      const strategy = experiment.model_strategy ?? {};
      const baseline = experiment.formal_baseline ?? {};
      const fixtures = Array.isArray(experiment.predictions) ? experiment.predictions : [];
      const rows = fixtures
        .map((prediction) => {
          const formal = experimentFixture(prediction, "baseline_prediction");
          const candidate = experimentFixture(prediction, "prediction");
          return `
            <article class="experiment-fixture">
              <div class="experiment-fixture-heading">
                <div>
                  <strong>${escapeHtml(teamName(formal, "team_a"))} <span class="versus">VS</span> ${escapeHtml(teamName(formal, "team_b"))}</strong>
                  <p>${escapeHtml(formal.fixture.kickoff_utc ?? "-")}</p>
                </div>
                <div class="experiment-fixture-statuses">
                  ${experimentResultMarkup(formal.fixture_key)}
                  <span class="experiment-status">&#x4EC5;&#x89C2;&#x5BDF;</span>
                </div>
              </div>
              <div class="experiment-model-grid">
                ${experimentModelMarkup("&#x6B63;&#x5F0F;&#x51BB;&#x7ED3;&#x6A21;&#x578B;", formal, "formal")}
                ${experimentModelMarkup("&#x4E09;&#x8282;&#x594F;&#x5B9E;&#x9A8C;&#x5019;&#x9009;", candidate, "candidate")}
              </div>
            </article>`;
        })
        .join("");
      return `
        <section class="experiment-record">
          <div class="experiment-record-heading">
            <div>
              <p class="eyebrow">${escapeHtml(experiment.competition_id ?? "-")}</p>
              <h3>${escapeHtml(strategy.model_class ?? "TwoStageVenueScoreModel")}</h3>
            </div>
            <p>&#x5BF9;&#x7167;&#x57FA;&#x7EBF;: ${escapeHtml(baseline.snapshot_id ?? "-")}</p>
          </div>
          <p class="experiment-warning">&#x8BE5;&#x5019;&#x9009;&#x5728;&#x72EC;&#x7ACB;&#x65F6;&#x95F4;&#x524D;&#x5411;&#x56DE;&#x6D4B;&#x4E2D;&#x672A;&#x901A;&#x8FC7;&#x9A8C;&#x6536;&#xFF0C;&#x4E0D;&#x7528;&#x4E8E;&#x6B63;&#x5F0F;&#x9884;&#x6D4B;&#x3001;&#x7ED3;&#x679C;&#x9A8C;&#x6536;&#x6216;&#x6A21;&#x578B;&#x5347;&#x7EA7;&#x3002;</p>
          <div class="experiment-fixture-list">${rows}</div>
        </section>`;
    })
    .join("");
}

function renderCompetitionOptions() {
  const current = elements.competition.value;
  const options = (state.catalog?.competitions ?? [])
    .map(
      (competition) =>
        `<option value="${escapeHtml(competition.competition_id)}">${escapeHtml(competition.competition_id)}</option>`,
    )
    .join("");
  elements.competition.innerHTML = `<option value="">全部赛事域</option>${options}`;
  elements.competition.value = current;
}

function allScorelines(fixture) {
  const prediction = fixture.prediction ?? {};
  const scorelineMap = prediction.ft90_score_probs;
  if (scorelineMap && typeof scorelineMap === "object") {
    return Object.entries(scorelineMap)
      .filter(([, probability]) => typeof probability === "number")
      .map(([score, probability]) => ({ score, probability }))
      .sort((left, right) => right.probability - left.probability || left.score.localeCompare(right.score));
  }
  const thresholdScorelines = prediction.scorelines_at_or_above_threshold;
  if (Array.isArray(thresholdScorelines)) {
    return thresholdScorelines
      .filter((scoreline) => typeof scoreline?.probability === "number")
      .sort((left, right) => right.probability - left.probability || left.score.localeCompare(right.score));
  }
  return Array.isArray(prediction.top_scorelines)
    ? prediction.top_scorelines
        .filter((scoreline) => typeof scoreline?.probability === "number")
        .sort((left, right) => right.probability - left.probability || left.score.localeCompare(right.score))
    : [];
}

function scorelines(fixture) {
  return allScorelines(fixture).filter(
    (scoreline) => scoreline.probability >= SCORELINE_DISPLAY_THRESHOLD,
  );
}

function visibleScorelineProbabilityMass(visibleScorelines) {
  return visibleScorelines.reduce((total, scoreline) => {
    const goals = scoreline.score.split("-").map(Number);
    return goals.length === 2 && Number.isInteger(goals[0]) && Number.isInteger(goals[1]) &&
      typeof scoreline.probability === "number"
      ? total + scoreline.probability
      : total;
  }, 0);
}

function visibleScorelineResultProbabilities(fixture, visibleScorelines = scorelines(fixture)) {
  const visibleMass = visibleScorelineProbabilityMass(visibleScorelines);
  if (!Number.isFinite(visibleMass) || visibleMass <= 0) {
    return null;
  }
  const outcomeMass = {
    team_a_win: 0,
    draw: 0,
    team_b_win: 0,
  };
  for (const scoreline of visibleScorelines) {
    const goals = scoreline.score.split("-").map(Number);
    if (
      goals.length !== 2 ||
      !Number.isInteger(goals[0]) ||
      !Number.isInteger(goals[1]) ||
      typeof scoreline.probability !== "number"
    ) {
      continue;
    }
    outcomeMass[resultKey(goals[0], goals[1])] += scoreline.probability;
  }
  return {
    team_a_win: outcomeMass.team_a_win / visibleMass,
    draw: outcomeMass.draw / visibleMass,
    team_b_win: outcomeMass.team_b_win / visibleMass,
    visible_mass: visibleMass,
  };
}

function totalGoalsForScoreline(scoreline) {
  const goals = scoreline.score.split("-").map(Number);
  if (goals.length !== 2 || !Number.isInteger(goals[0]) || !Number.isInteger(goals[1])) {
    return null;
  }
  return goals[0] + goals[1];
}

function scorelineBranchMarkup(fixture, visibleScorelines, totalGoals, actualScore) {
  const all = allScorelines(fixture);
  const primary = all[0] ?? null;
  const highGoal = all.find((scoreline) => (totalGoalsForScoreline(scoreline) ?? -1) >= 3) ?? null;
  const lowGoalScorelines = visibleScorelines.filter(
    (scoreline) => (totalGoalsForScoreline(scoreline) ?? Infinity) <= 2,
  );
  const highGoalScorelines = visibleScorelines.filter(
    (scoreline) => (totalGoalsForScoreline(scoreline) ?? -1) >= 3,
  );
  const signalMarkup = primary
    ? `
      <div class="scoreline-signal-grid">
        <div class="scoreline-signal">
          <span>&#x6700;&#x53EF;&#x80FD;&#x7CBE;&#x786E;&#x6BD4;&#x5206;</span>
          <strong>${escapeHtml(primary.score)}</strong>
          <small>&#x5355;&#x4E00;&#x6BD4;&#x5206; ${percent(primary.probability)}</small>
        </div>
        <div class="scoreline-signal scoreline-signal-high">
          <span>&#x9AD8;&#x8FDB;&#x7403;&#x5206;&#x652F;</span>
          <strong>${highGoal ? escapeHtml(highGoal.score) : "-"}</strong>
          <small>${highGoal ? `&#x5355;&#x4E00;&#x6BD4;&#x5206; ${percent(highGoal.probability)} &#x00B7; 3+ &#x7403; ${percent(totalGoals.threePlus)}` : "&#x6CA1;&#x6709;&#x53EF;&#x7528;&#x6BD4;&#x5206;&#x77E9;&#x9635;"}</small>
        </div>
      </div>`
    : "";
  const groupMarkup = (title, probability, values, extraClass) => `
    <section class="scoreline-branch ${extraClass}">
      <div class="scoreline-branch-heading">
        <span>${title}</span>
        <strong>${percent(probability)}</strong>
      </div>
      <div class="scoreline-grid">${values
        .map(
          (scoreline) => `
            <div class="scoreline-chip ${scoreline.score === actualScore ? "scoreline-chip-actual" : ""}">
              <span>${escapeHtml(scoreline.score)}</span>
              <strong>${percent(scoreline.probability)}</strong>
            </div>`,
        )
        .join("") || '<p class="empty-state">&#x6B64;&#x5206;&#x652F;&#x6CA1;&#x6709;&#x8FBE;&#x5230; 5% &#x7684;&#x7CBE;&#x786E;&#x6BD4;&#x5206;&#x3002;</p>'}</div>
    </section>`;
  const lowGoalProbability =
    typeof totalGoals.threePlus === "number" ? 1 - totalGoals.threePlus : null;
  return `
    ${signalMarkup}
    <div class="scoreline-branch-grid">
      ${groupMarkup("0-2 &#x7403;&#x6BD4;&#x5206;", lowGoalProbability, lowGoalScorelines, "scoreline-branch-low")}
      ${groupMarkup("3+ &#x7403;&#x6BD4;&#x5206;", totalGoals.threePlus, highGoalScorelines, "scoreline-branch-high")}
    </div>`;
}

function totalGoalProbabilities(fixture) {
  const scorelineMap = fixture.prediction?.ft90_score_probs;
  if (!scorelineMap || typeof scorelineMap !== "object") {
    return { threePlus: null, fourPlus: null };
  }
  let threePlus = 0;
  let fourPlus = 0;
  for (const [scoreline, probability] of Object.entries(scorelineMap)) {
    const goals = scoreline.split("-").map(Number);
    if (
      goals.length !== 2 ||
      !Number.isInteger(goals[0]) ||
      !Number.isInteger(goals[1]) ||
      typeof probability !== "number"
    ) {
      continue;
    }
    const totalGoals = goals[0] + goals[1];
    if (totalGoals >= 3) {
      threePlus += probability;
    }
    if (totalGoals >= 4) {
      fourPlus += probability;
    }
  }
  return { threePlus, fourPlus };
}

function expectedTotalGoals(fixture) {
  const expectedGoals = fixture.prediction?.expected_goals;
  const home = expectedGoals?.team_a_ft90;
  const away = expectedGoals?.team_b_ft90;
  return typeof home === "number" && typeof away === "number" ? home + away : null;
}

function resultKey(teamAGoals, teamBGoals) {
  if (teamAGoals === teamBGoals) {
    return "draw";
  }
  return teamAGoals > teamBGoals ? "team_a_win" : "team_b_win";
}

function resultLabel(result) {
  return {
    team_a_win: "主胜",
    draw: "平",
    team_b_win: "客胜",
  }[result] ?? "-";
}

function predictedResultKey(probabilities) {
  return ["team_a_win", "draw", "team_b_win"].reduce((best, candidate) =>
    probabilities[candidate] > probabilities[best] ? candidate : best,
  );
}

function fixtureVerificationMarkup(fixture, actualScore) {
  const result = fixture.result_archive;
  if (!result || !actualScore) {
    return "";
  }
  const probabilities = fixture.ft90_result_probabilities;
  const actualResult = resultKey(result.ft_a, result.ft_b);
  const predictedResult = predictedResultKey(probabilities);
  const resultHit = predictedResult === actualResult;
  const actualScoreProbability = fixture.prediction?.ft90_score_probs?.[actualScore];
  const scorelineVisible =
    typeof actualScoreProbability === "number" && actualScoreProbability >= SCORELINE_DISPLAY_THRESHOLD;
  return `
    <p class="detail-section-title">验收记录</p>
    <div class="verification-grid">
      <div class="verification-block ${resultHit ? "verification-hit" : "verification-miss"}">
        <span>胜平负</span>
        <strong>${resultHit ? "命中" : "未命中"}</strong>
        <small>预测 ${resultLabel(predictedResult)} · 实际 ${resultLabel(actualResult)}</small>
      </div>
      <div class="verification-block ${scorelineVisible ? "verification-hit" : "verification-miss"}">
        <span>精确比分（>= 5%）</span>
        <strong>${scorelineVisible ? "命中" : "未命中"}</strong>
        <small>实际 ${escapeHtml(actualScore)} · 模型 ${percent(actualScoreProbability)}</small>
      </div>
    </div>`;
}

function fixtureCard(fixture) {
  const selected = fixture.fixture_key === state.selectedFixtureKey;
  const probabilities = visibleScorelineResultProbabilities(fixture) ?? {};
  const status = fixture.lifecycle.status;
  return `
    <button class="fixture-card ${selected ? "fixture-card-selected" : ""}" type="button" data-fixture-key="${escapeHtml(fixture.fixture_key)}">
      <span class="fixture-card-header">
        <span>${escapeHtml(fixture.competition_id)} · ${escapeHtml(fixture.fixture.kickoff_utc)}</span>
        <span class="status-badge ${statusClass(status)}">${escapeHtml(lifecycleLabel(status))}</span>
      </span>
      <span class="team-row">
        <strong>${escapeHtml(teamName(fixture, "team_a"))}</strong>
        <span class="versus">VS</span>
        <strong>${escapeHtml(teamName(fixture, "team_b"))}</strong>
      </span>
      <span class="probability-summary visible-scoreline-result-probabilities" title="&#x4EC5;&#x4F7F;&#x7528;&#x5C55;&#x793A;&#x7684; >= 5% &#x7CBE;&#x786E;&#x6BD4;&#x5206;&#x5F52;&#x4E00;">
        <span>主胜<strong>${percent(probabilities.team_a_win)}</strong></span>
        <span>平<strong>${percent(probabilities.draw)}</strong></span>
        <span>客胜<strong>${percent(probabilities.team_b_win)}</strong></span>
      </span>
    </button>`;
}

function renderFixtures() {
  const fixtures = visibleFixtures();
  elements.fixtureCount.textContent = `共 ${fixtures.length} 场`;
  if (!fixtures.length) {
    elements.fixtureList.innerHTML = '<p class="empty-state">当前筛选条件下没有比赛档案。</p>';
    elements.detailPanel.innerHTML = '<p class="detail-placeholder">请选择其他赛事域或生命周期状态。</p>';
    return;
  }
  if (!fixtures.some((fixture) => fixture.fixture_key === state.selectedFixtureKey)) {
    state.selectedFixtureKey = fixtures[0].fixture_key;
  }
  elements.fixtureList.innerHTML = fixtures.map(fixtureCard).join("");
  document.querySelectorAll("[data-fixture-key]").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedFixtureKey = button.dataset.fixtureKey;
      renderFixtures();
      renderDetail();
    });
  });
  renderDetail();
}

function renderDetail() {
  const fixture = visibleFixtures().find((item) => item.fixture_key === state.selectedFixtureKey);
  if (!fixture) {
    elements.detailPanel.innerHTML = '<p class="detail-placeholder">选择一场比赛查看比分概率与档案记录。</p>';
    return;
  }
  const visibleScorelines = scorelines(fixture);
  const probability = visibleScorelineResultProbabilities(fixture, visibleScorelines) ?? {};
  const result = fixture.result_archive;
  const actualScore = result ? `${result.ft_a}-${result.ft_b}` : null;
  const totalGoals = totalGoalProbabilities(fixture);
  const expectedGoals = expectedTotalGoals(fixture);
  const scorelineMarkup = scorelineBranchMarkup(fixture, visibleScorelines, totalGoals, actualScore);
  const resultMarkup = result
    ? `<div class="result-row"><span><span class="detail-label">FT90 实际赛果</span>${escapeHtml(teamName(fixture, "team_a"))} - ${escapeHtml(teamName(fixture, "team_b"))}</span><strong>${result.ft_a} - ${result.ft_b}</strong></div>`
    : `<div class="result-row"><span><span class="detail-label">下一步</span>${escapeHtml(lifecycleLabel(fixture.lifecycle.status))}</span><strong>${escapeHtml(fixture.lifecycle.next_action ?? "等待状态同步")}</strong></div>`;
  const resultHash = result?.sha256 ?? "尚无 FT90 赛果档案";
  elements.detailPanel.innerHTML = `
    <div class="detail-title-row">
      <div>
        <p class="eyebrow">${escapeHtml(fixture.competition_id)}</p>
        <h3>${escapeHtml(teamName(fixture, "team_a"))} <span class="versus">VS</span> ${escapeHtml(teamName(fixture, "team_b"))}</h3>
      </div>
      <span class="status-badge ${statusClass(fixture.lifecycle.status)}">${escapeHtml(lifecycleLabel(fixture.lifecycle.status))}</span>
    </div>
    <p class="detail-meta">${escapeHtml(fixture.fixture.kickoff_utc)} · 快照 ${escapeHtml(fixture.snapshot.snapshot_id)}</p>
    <p class="detail-section-title">FT90 胜平负概率</p>
    <div class="result-probability-grid visible-scoreline-result-probabilities" title="&#x4EC5;&#x4F7F;&#x7528;&#x5C55;&#x793A;&#x7684; >= 5% &#x7CBE;&#x786E;&#x6BD4;&#x5206;&#x5F52;&#x4E00;">
      <div class="probability-block"><span>主胜</span><strong>${percent(probability.team_a_win)}</strong></div>
      <div class="probability-block"><span>平</span><strong>${percent(probability.draw)}</strong></div>
      <div class="probability-block"><span>客胜</span><strong>${percent(probability.team_b_win)}</strong></div>
    </div>
    <p class="detail-section-title">FT90 总进球概率</p>
    <div class="result-probability-grid">
      <div class="probability-block"><span>预期总进球</span><strong>${typeof expectedGoals === "number" ? expectedGoals.toFixed(2) : "-"}</strong></div>
      <div class="probability-block"><span>3 球或更多</span><strong>${percent(totalGoals.threePlus)}</strong></div>
      <div class="probability-block"><span>4 球或更多</span><strong>${percent(totalGoals.fourPlus)}</strong></div>
    </div>
    <p class="detail-section-title">比分路径（精确比分仅展示 >= 5%）</p>
    <div class="scoreline-distribution">${scorelineMarkup || '<p class="empty-state">快照未包含比分概率。</p>'}</div>
    ${resultMarkup}
    ${fixtureVerificationMarkup(fixture, actualScore)}
    <details class="archive-details">
      <summary>档案校验</summary>
      <div class="archive-row"><span>预测快照 SHA-256</span><code>${escapeHtml(fixture.snapshot.sha256)}</code></div>
      <div class="archive-row"><span>赛果档案 SHA-256</span><code>${escapeHtml(resultHash)}</code></div>
    </details>`;
}

function setConnectionStatus(text, isError = false) {
  elements.connectionStatus.innerHTML = `<span class="status-dot" aria-hidden="true"></span>${escapeHtml(text)}`;
  elements.connectionStatus.querySelector(".status-dot").style.background = isError ? "#df7272" : "#77c784";
}

async function loadCatalog() {
  elements.refresh.disabled = true;
  setConnectionStatus("正在读取本地档案");
  const search = new URLSearchParams();
  if (elements.competition.value) {
    search.set("competition_id", elements.competition.value);
  }
  if (elements.lifecycle.value) {
    search.set("lifecycle_status", elements.lifecycle.value);
  }
  try {
    const response = await fetch(`/api/catalog?${search.toString()}`, { cache: "no-store" });
    if (!response.ok) {
      throw new Error("无法读取本地目录索引");
    }
    state.catalog = await response.json();
    await loadExperiments();
    renderCompetitionOptions();
    renderSummary();
    renderFixtures();
    renderLifecycleBoard();
    setConnectionStatus("本地档案已连接");
  } catch (error) {
    elements.fixtureList.innerHTML = `<p class="empty-state">${escapeHtml(error.message)}</p>`;
    elements.detailPanel.innerHTML = '<p class="detail-placeholder">请先运行 sync-catalog，再刷新此页面。</p>';
    elements.lifecycleBoard.innerHTML = `<p class="empty-state">${escapeHtml(error.message)}</p>`;
    setConnectionStatus("本地档案不可用", true);
  } finally {
    elements.refresh.disabled = false;
  }
}

async function loadExperiments() {
  try {
    const [response, catalogResponse] = await Promise.all([
      fetch("/api/experiments", { cache: "no-store" }),
      fetch("/api/catalog", { cache: "no-store" }),
    ]);
    if (!response.ok || !catalogResponse.ok) {
      throw new Error("Experiment archive is unavailable");
    }
    const [payload, catalogPayload] = await Promise.all([response.json(), catalogResponse.json()]);
    state.experiments = Array.isArray(payload.experiments) ? payload.experiments : [];
    state.experimentFixtures = Array.isArray(catalogPayload.fixtures) ? catalogPayload.fixtures : [];
    renderExperimentComparisons();
  } catch (error) {
    state.experiments = [];
    state.experimentFixtures = [];
    if (elements.experimentBoard) {
      elements.experimentBoard.innerHTML = `<p class="empty-state">${escapeHtml(error.message)}</p>`;
    }
  }
}

function lifecycleActionMessage(actionKey, payload) {
  const outcomes = Array.isArray(payload.outcomes) ? payload.outcomes : [];
  if (actionKey === "reconcile_pending_results") {
    const completed = outcomes
      .filter((outcome) => outcome.status === "completed")
      .map((outcome) => outcome.competition_id);
    const notReady = outcomes
      .filter((outcome) => outcome.status === "not_ready")
      .map((outcome) => outcome.competition_id);
    if (completed.length && notReady.length) {
      return `已完成 ${completed.join("、")} 的赛果同步与验收；${notReady.join("、")} 尚等待官方 FT90 赛果。`;
    }
    if (completed.length) {
      return `已完成 ${completed.join("、")} 的赛果同步与验收。`;
    }
    return "已检查当前所有待验收赛事，赛果仍等待官方发布。";
  }
  const verified = outcomes.filter((outcome) => outcome.status === "verified").length;
  return `已核验 ${verified} 份训练数据更新；正式模型策略未自动替换。`;
}

async function runLifecycleAction(actionKey) {
  const action = lifecycleActionDefinitions[actionKey];
  if (!action || state.lifecycleActionPending !== null) {
    return;
  }
  state.lifecycleActionPending = actionKey;
  renderLifecycleBoard();
  setConnectionStatus("正在执行本地生命周期操作");
  try {
    const response = await fetch(action.endpoint, {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail ?? "本地生命周期操作未完成");
    }
    state.lifecycleActionFeedback = {
      text: lifecycleActionMessage(actionKey, payload),
      isError: false,
    };
    await loadCatalog();
    setConnectionStatus("本地生命周期操作完成");
  } catch (error) {
    state.lifecycleActionFeedback = {
      text: error.message,
      isError: true,
    };
    renderLifecycleBoard();
    setConnectionStatus("本地生命周期操作未完成", true);
  } finally {
    state.lifecycleActionPending = null;
    renderLifecycleBoard();
  }
}

elements.competition.addEventListener("change", () => {
  state.selectedFixtureKey = null;
  loadCatalog();
});
elements.lifecycle.addEventListener("change", () => {
  state.selectedFixtureKey = null;
  loadCatalog();
});
elements.search.addEventListener("input", (event) => {
  state.searchTerm = event.target.value;
  renderFixtures();
});
elements.refresh.addEventListener("click", loadCatalog);
elements.lifecycleBoard.addEventListener("click", (event) => {
  const button = event.target.closest("[data-lifecycle-action]");
  if (!button || button.disabled) {
    return;
  }
  runLifecycleAction(button.dataset.lifecycleAction);
});
elements.navItems.forEach((item) => {
  item.addEventListener("click", (event) => {
    event.preventDefault();
    setView(item.dataset.view);
    window.scrollTo(0, 0);
  });
});
window.addEventListener("hashchange", () => {
  setView(requestedView(), false);
});

setView(requestedView(), false);
loadCatalog();

window.setInterval(() => {
  if (state.view === "experiments" && document.visibilityState === "visible") {
    void loadCatalog();
  }
}, EXPERIMENT_AUTO_REFRESH_MS);
