// ── views/overview.js ───────────────────────────────────────────────────
// Overview page: high-level system stats, task health, sparklines, charts.

const OverviewView = async (main, params, ctx) => {
  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, 'Overview'),
      Components.el('div', { class: 'page-subtitle' }, 'System-wide health and recent activity'),
    ),
  ));

  // Loading skeletons
  const grid = Components.el('div', { class: 'stats-grid' },
    ...Array(8).fill(null).map(() => Components.skeleton({ height: '88px' })),
  );
  main.appendChild(grid);

  try {
    const data = await Api.get('/api/overview');
    grid.innerHTML = '';
    renderOverview(main, data, ctx);
  } catch (e) {
    grid.innerHTML = '';
    main.appendChild(Components.emptyState({
      icon: '⚠',
      title: 'Failed to load overview',
      desc: e.message,
    }));
    Toast.error(`Overview load failed: ${e.message}`);
  }
};

function renderOverview(main, d, ctx) {
  const counts = d.counts || {};
  const ts = counts.task_stats || {};

  // ── System counts (8 cards) ─────────────────────────────────────────
  main.appendChild(Components.el('div', { class: 'section-header' },
    Components.el('div', { class: 'section-title' }, 'System'),
  ));
  main.appendChild(Components.statsGrid([
    { label: 'Memories', value: counts.memories || 0, sub: `${counts.memories_active || 0} active` },
    { label: 'Skills',   value: counts.skills || 0 },
    { label: 'Bookmarks', value: counts.bookmarks || 0 },
    { label: 'Snippets', value: counts.snippets || 0 },
    { label: 'Decisions', value: counts.decisions || 0 },
    { label: 'Tasks',    value: counts.tasks || 0, sub: `${counts.tasks_pending || 0} pending` },
    { label: 'DB Size',  value: `${d.db_size_mb || 0} MB` },
    { label: 'WAL Size', value: `${d.wal_size_mb || 0} MB` },
  ]));

  // ── Task health (5 cards) ───────────────────────────────────────────
  main.appendChild(Components.el('div', { class: 'section-header' },
    Components.el('div', { class: 'section-title' }, 'Task Health'),
    Components.el('span', { class: 'section-action', onclick: () => ctx.navigate('tasks') }, 'View all →'),
  ));
  main.appendChild(Components.statsGrid([
    {
      label: 'Completion (7d)',
      value: `${ts.completion_rate_7d || 0}%`,
      sub: `${ts.completed_7d || 0}/${ts.created_7d || 0} created`,
    },
    {
      label: 'Completion (30d)',
      value: `${ts.completion_rate_30d || 0}%`,
      sub: `${ts.completed_30d || 0}/${ts.created_30d || 0} created`,
    },
    {
      label: 'Overdue',
      value: ts.overdue || 0,
      sub: 'past due date',
      alert: ts.overdue ? 'danger' : null,
    },
    {
      label: 'Due Soon',
      value: ts.due_soon || 0,
      sub: 'next 7 days',
      alert: ts.due_soon ? 'warn' : null,
    },
    {
      label: '14d Activity',
      value: '',
      sub: 'tasks + memories per day',
    },
  ]));
  // Add sparkline inside the last card
  const lastCard = main.querySelector('.stats-grid:last-of-type .card:last-child');
  if (lastCard) {
    const combined = [];
    const tasks = ts.created_per_day || [];
    const mems = ts.memories_per_day || [];
    for (let i = 0; i < tasks.length; i++) {
      combined.push((tasks[i] || 0) + (mems[i] || 0) * 0.3); // weighted
    }
    const sp = Components.sparkline(combined, { width: 160, height: 30 });
    lastCard.querySelector('.card-value').appendChild(sp);
  }

  // ── Breakdown: by priority + by status side-by-side ─────────────────
  const pri = ts.by_priority || {};
  const sta = ts.by_status || {};
  const totalTasks = Object.values(sta).reduce((a, b) => a + b, 0) || 1;
  const totalPri = Object.values(pri).reduce((a, b) => a + b, 0) || 1;

  const colorPri = {
    critical: 'var(--red)', high: 'var(--orange)', medium: 'var(--yellow)', low: 'var(--muted)',
  };
  const colorSta = {
    done: 'var(--green)', in_progress: 'var(--yellow)', pending: 'var(--accent)', cancelled: 'var(--muted)',
  };

  const priChart = Components.el('div', { class: 'card' },
    Components.el('div', { class: 'card-title' }, 'By Priority'),
    ...['critical', 'high', 'medium', 'low'].filter(p => pri[p]).map(p =>
      Components.barRow({ label: p, count: pri[p], total: totalPri, color: colorPri[p] }),
    ),
  );

  const staChart = Components.el('div', { class: 'card' },
    Components.el('div', { class: 'card-title' }, 'By Status'),
    ...['done', 'in_progress', 'pending', 'cancelled'].filter(s => sta[s]).map(s =>
      Components.barRow({ label: s.replace('_', ' '), count: sta[s], total: totalTasks, color: colorSta[s] }),
    ),
  );

  main.appendChild(Components.el('div', { class: 'section-header' },
    Components.el('div', { class: 'section-title' }, 'Task Breakdown'),
  ));
  main.appendChild(Components.el('div', { class: 'split' }, priChart, staChart));

  // ── Memory categories (donut) ───────────────────────────────────────
  const cats = (d.categories || []).filter(c => c.count > 0);
  if (cats.length > 0) {
    const catColors = {
      insight: 'var(--accent)', gotcha: 'var(--yellow)', error: 'var(--red)',
      blocker: 'var(--orange)', decision: 'var(--purple)', correction: 'var(--green)',
      fact: 'var(--muted)', pattern: '#f0f', solution: 'var(--accent)', lesson: 'var(--green)',
    };
    const donut = Components.donut(
      cats.map(c => ({ value: c.count, color: catColors[c.category] || 'var(--muted)' })),
      { size: 180 },
    );
    const legend = Components.el('div', { style: { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px 16px', marginTop: '16px' } },
      ...cats.map(c =>
        Components.el('div', { style: { display: 'flex', alignItems: 'center', gap: '8px', fontSize: '12px' } },
          Components.el('span', { style: { width: '10px', height: '10px', borderRadius: '2px', background: catColors[c.category] || 'var(--muted)' } }),
          Components.el('span', { class: 'text-strong' }, c.category),
          Components.el('span', { class: 'text-muted' }, c.count),
        ),
      ),
    );
    const pieCard = Components.el('div', { class: 'card' },
      Components.el('div', { class: 'card-title', style: { marginBottom: '12px' } }, 'Memory Categories'),
      Components.el('div', { style: { textAlign: 'center' } }, donut, legend),
    );
    main.appendChild(Components.el('div', { class: 'section-header' },
      Components.el('div', { class: 'section-title' }, 'Memory Distribution'),
      Components.el('span', { class: 'section-action', onclick: () => ctx.navigate('memories') }, 'Browse memories →'),
    ));
    main.appendChild(pieCard);
  }

  // ── Top tags ────────────────────────────────────────────────────────
  if ((ts.top_tags || []).length > 0) {
    main.appendChild(Components.el('div', { class: 'section-header' },
      Components.el('div', { class: 'section-title' }, 'Top Tags'),
    ));
    main.appendChild(Components.el('div', { class: 'card', style: { display: 'flex', flexWrap: 'wrap', gap: '6px' } },
      ...ts.top_tags.map(([tag, cnt]) =>
        Components.el('span', { class: 'chip', style: { fontSize: '12px', padding: '3px 10px' } }, `${tag} · ${cnt}`),
      ),
    ));
  }

  // ── System info (small) ─────────────────────────────────────────────
  main.appendChild(Components.el('div', { class: 'section-header' },
    Components.el('div', { class: 'section-title' }, 'System'),
  ));
  main.appendChild(Components.statsGrid([
    {
      label: 'LLM Model',
      value: d.llm?.model === 'none' ? 'lazy-load' : (d.llm?.model || 'none'),
      sub: d.llm?.model === 'none'
        ? 'loaded on first memory_save'
        : `${d.llm?.calls || 0} calls, ${d.llm?.avg_latency_ms || 0}ms avg`,
    },
    { label: 'Embed Model', value: d.embedding?.model || 'none', sub: `${d.embedding?.dim || 0}d` },
    { label: 'Schema', value: d.schema_version || '?', sub: 'version' },
    { label: 'Uptime', value: d.uptime || '?', sub: 'this session' },
  ]));

  // Health pill update
  if (ctx.updateHealth) ctx.updateHealth(d);
}