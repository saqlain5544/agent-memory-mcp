// ── views/memories.js ────────────────────────────────────────────────────
// Memories page: searchable, filterable table with detail modal.

const MemoriesView = async (main, params, ctx) => {
  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, 'Memories'),
      Components.el('div', { class: 'page-subtitle' }, 'Saved insights, gotchas, decisions, and facts'),
    ),
  ));

  // Filter bar
  const filterBar = Components.el('div', { class: 'search-bar' },
    Components.el('input', {
      class: 'input',
      placeholder: 'Search memories...',
      id: 'mem-search',
    }),
    Components.el('select', { class: 'select', id: 'mem-cat' },
      Components.el('option', { value: '' }, 'All categories'),
      ...['insight', 'gotcha', 'error', 'blocker', 'fact', 'decision', 'correction', 'pattern', 'custom']
        .map(c => Components.el('option', { value: c }, c)),
    ),
  );
  main.appendChild(filterBar);

  const tableWrap = Components.el('div', { class: 'table-wrap' });
  main.appendChild(tableWrap);

  let timer;
  const onSearch = () => {
    clearTimeout(timer);
    timer = setTimeout(reload, 300);
  };
  filterBar.querySelector('#mem-search').addEventListener('input', onSearch);
  filterBar.querySelector('#mem-cat').addEventListener('change', reload);

  async function reload() {
    const q = filterBar.querySelector('#mem-search').value || '';
    const cat = filterBar.querySelector('#mem-cat').value || '';
    tableWrap.innerHTML = '';
    tableWrap.appendChild(Components.skeleton({ height: '300px' }));
    try {
      const data = await Api.get('/api/memories', { query: { q, category: cat, limit: 200 } });
      render(tableWrap, data, ctx);
    } catch (e) {
      tableWrap.innerHTML = '';
      tableWrap.appendChild(Components.emptyState({
        icon: '⚠',
        title: 'Failed to load memories',
        desc: e.message,
      }));
    }
  }

  await reload();
};

function render(wrap, d, ctx) {
  wrap.innerHTML = '';
  if (!d.items || d.items.length === 0) {
    wrap.appendChild(Components.emptyState({
      icon: '🧠',
      title: 'No memories yet',
      desc: 'Save insights, gotchas, and decisions from your agent sessions — they\'ll appear here.',
    }));
    return;
  }
  const table = Components.el('table', { class: 'data' });
  const thead = Components.el('thead', null,
    Components.el('tr', null,
      Components.el('th', { style: { width: '120px' } }, 'Category'),
      Components.el('th', null, 'Excerpt'),
      Components.el('th', { style: { width: '160px' } }, 'Tags'),
      Components.el('th', { style: { width: '90px' } }, 'Conf'),
      Components.el('th', { style: { width: '80px' } }, 'Recalls'),
    ),
  );
  const tbody = Components.el('tbody');
  for (const m of d.items) {
    const tr = Components.el('tr', null,
      Components.el('td', null,
        Components.el('span', { class: 'badge ' + Fmt.categoryClass(m.category) }, m.category),
      ),
      Components.el('td', null,
        Components.el('a', {
          href: '/memory/' + encodeURIComponent(m.uri),
          onclick: (e) => { e.preventDefault(); ctx.navigate('memory', m.uri); },
        }, m.excerpt || m.content || ''),
      ),
      Components.el('td', null,
        ...(m.tags || []).slice(0, 3).map(t => Components.el('span', { class: 'chip' }, t)),
      ),
      Components.el('td', { class: 'text-mono' }, (m.confidence || 0).toFixed(2)),
      Components.el('td', { class: 'text-muted' }, m.recall_count || 0),
    );
    tbody.appendChild(tr);
  }
  table.appendChild(thead);
  table.appendChild(tbody);
  wrap.appendChild(table);

  // Total count footer
  wrap.appendChild(Components.el('div', { style: { padding: '12px', fontSize: '12px', color: 'var(--muted)' } },
    `${d.total} total`,
  ));
}