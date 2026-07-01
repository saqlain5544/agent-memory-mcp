// ── views/list.js ───────────────────────────────────────────────────────
// Generic list view for skills/bookmarks/snippets/decisions.
// Each system has a small renderer registered below.

const ListView = async (main, params, ctx, config) => {
  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, config.title),
      Components.el('div', { class: 'page-subtitle' }, config.subtitle),
    ),
  ));

  const wrap = Components.el('div', { class: 'table-wrap' });
  main.appendChild(wrap);
  wrap.appendChild(Components.skeleton({ height: '200px' }));

  try {
    const data = await Api.get(config.endpoint);
    wrap.innerHTML = '';
    if (!data.items || data.items.length === 0) {
      wrap.appendChild(Components.emptyState({
        icon: config.emptyIcon,
        title: config.emptyTitle,
        desc: config.emptyDesc,
      }));
      return;
    }
    renderTable(wrap, data.items, config);
  } catch (e) {
    wrap.innerHTML = '';
    wrap.appendChild(Components.emptyState({
      icon: '⚠',
      title: 'Failed to load',
      desc: e.message,
    }));
  }
};

function renderTable(wrap, items, config) {
  const table = Components.el('table', { class: 'data' });
  const thead = Components.el('thead', null,
    Components.el('tr', null,
      ...config.columns.map(c => Components.el('th', { style: c.width ? { width: c.width } : {} }, c.label)),
    ),
  );
  const tbody = Components.el('tbody');
  for (const item of items) {
    const row = config.row(item);
    if (config.onClick) row.style.cursor = 'pointer';
    if (config.onClick) row.addEventListener('click', () => config.onClick(item));
    tbody.appendChild(row);
  }
  table.appendChild(thead);
  table.appendChild(tbody);
  wrap.appendChild(table);
  wrap.appendChild(Components.el('div', { style: { padding: '12px', fontSize: '12px', color: 'var(--muted)' } },
    `${items.length} total`,
  ));
}

// ── Skills ──────────────────────────────────────────────────────────────
const SkillsView = (main, params, ctx) => ListView(main, params, ctx, {
  title: 'Skills',
  subtitle: 'Multi-step procedures that auto-load on trigger keywords',
  endpoint: '/api/skills',
  emptyIcon: '🛠',
  emptyTitle: 'No skills yet',
  emptyDesc: 'Save reusable procedures with skill_create — they\'ll appear here.',
  columns: [
    { label: 'Name', width: '180px' },
    { label: 'Triggers' },
    { label: 'Created', width: '140px' },
    { label: 'Last used', width: '140px' },
  ],
  row: (s) => Components.el('tr', null,
    Components.el('td', { class: 'mono' }, s.name),
    Components.el('td', null,
      ...(s.triggers || []).slice(0, 5).map(t => Components.el('span', { class: 'chip' }, t)),
    ),
    Components.el('td', { class: 'text-muted text-sm' }, Fmt.relativeTime(s.created_at)),
    Components.el('td', { class: 'text-muted text-sm' }, s.last_used_at ? Fmt.relativeTime(s.last_used_at) : 'never'),
  ),
});

// ── Bookmarks ───────────────────────────────────────────────────────────
const BookmarksView = (main, params, ctx) => ListView(main, params, ctx, {
  title: 'Bookmarks',
  subtitle: 'Saved URLs with tags for quick recall',
  endpoint: '/api/bookmarks',
  emptyIcon: '🔖',
  emptyTitle: 'No bookmarks yet',
  emptyDesc: 'Save URLs with bookmark_save — they\'ll appear here.',
  columns: [
    { label: 'Title', width: '220px' },
    { label: 'URL' },
    { label: 'Tags', width: '180px' },
    { label: 'Created', width: '140px' },
  ],
  row: (b) => Components.el('tr', null,
    Components.el('td', { class: 'text-strong' }, b.title || '—'),
    Components.el('td', null,
      Components.el('a', {
        href: b.url,
        target: '_blank',
        rel: 'noopener',
        class: 'text-mono',
        style: { fontSize: '12px' },
      }, (b.url || '').substring(0, 80)),
    ),
    Components.el('td', null,
      ...(b.tags || []).slice(0, 4).map(t => Components.el('span', { class: 'chip' }, t)),
    ),
    Components.el('td', { class: 'text-muted text-sm' }, Fmt.relativeTime(b.created_at)),
  ),
  onClick: (b) => { if (b.url) window.open(b.url, '_blank'); },
});

// ── Snippets ────────────────────────────────────────────────────────────
const SnippetsView = (main, params, ctx) => ListView(main, params, ctx, {
  title: 'Snippets',
  subtitle: 'Reusable code blocks with language tagging',
  endpoint: '/api/snippets',
  emptyIcon: '📋',
  emptyTitle: 'No snippets yet',
  emptyDesc: 'Save code with snippet_save — they\'ll appear here.',
  columns: [
    { label: 'Title', width: '200px' },
    { label: 'Lang', width: '80px' },
    { label: 'Description' },
    { label: 'Tags', width: '160px' },
  ],
  row: (s) => Components.el('tr', null,
    Components.el('td', { class: 'mono text-strong' }, s.title || '—'),
    Components.el('td', null,
      Components.el('span', { class: 'badge cat-insight' }, s.language || 'text'),
    ),
    Components.el('td', { style: { color: 'var(--muted)' } }, s.description || '—'),
    Components.el('td', null,
      ...(s.tags || []).slice(0, 3).map(t => Components.el('span', { class: 'chip' }, t)),
    ),
  ),
  onClick: (s) => {
    const body = Components.el('div', null,
      Components.el('div', { class: 'card-title' }, `${s.title} (${s.language})`),
      Components.el('div', { class: 'card-title', style: { marginTop: '12px' } }, 'Code'),
      Components.el('div', { class: 'code-block' }, s.code || ''),
    );
    Components.modal({ title: 'Snippet', body });
  },
});

// ── Decisions ───────────────────────────────────────────────────────────
const DecisionsView = (main, params, ctx) => ListView(main, params, ctx, {
  title: 'Decisions',
  subtitle: 'Architecture decision records (ADRs) and accepted choices',
  endpoint: '/api/decisions',
  emptyIcon: '⚖',
  emptyTitle: 'No decisions logged yet',
  emptyDesc: 'Save ADRs with decision_log_save — they\'ll appear here.',
  columns: [
    { label: 'Title', width: '200px' },
    { label: 'Choice' },
    { label: 'Status', width: '90px' },
    { label: 'Tags', width: '160px' },
  ],
  row: (d) => Components.el('tr', null,
    Components.el('td', { class: 'text-strong' }, d.title || '—'),
    Components.el('td', { style: { color: 'var(--text)' } }, (d.choice || '').substring(0, 100)),
    Components.el('td', null,
      Components.el('span', { class: 'badge ' + (d.status === 'accepted' ? 'cat-insight' : 'cat-fact') }, d.status || ''),
    ),
    Components.el('td', null,
      ...(d.tags || []).slice(0, 3).map(t => Components.el('span', { class: 'chip' }, t)),
    ),
  ),
  onClick: (d) => {
    const body = Components.el('div', null,
      Components.el('div', { class: 'card-title' }, 'Choice'),
      Components.el('div', { class: 'text-mono', style: { whiteSpace: 'pre-wrap', marginBottom: '12px' } }, d.choice || ''),
      d.context ? Components.el('div', null,
        Components.el('div', { class: 'card-title' }, 'Context'),
        Components.el('div', { style: { marginBottom: '12px' } }, d.context),
      ) : null,
      d.rationale ? Components.el('div', null,
        Components.el('div', { class: 'card-title' }, 'Rationale'),
        Components.el('div', { style: { marginBottom: '12px' } }, d.rationale),
      ) : null,
      (d.options || []).length ? Components.el('div', null,
        Components.el('div', { class: 'card-title' }, 'Options considered'),
        Components.el('ul', { style: { paddingLeft: '20px' } },
          ...d.options.map(o => Components.el('li', null, o)),
        ),
      ) : null,
    );
    Components.modal({ title: d.title || 'Decision', body });
  },
});