// ── views/tasks.js ──────────────────────────────────────────────────────
// Tasks page: filterable list + overdue/due-soon banners.

let _taskState = { status: '', priority: '', q: '' };

const TasksView = async (main, params, ctx) => {
  // Header
  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, 'Tasks'),
      Components.el('div', { class: 'page-subtitle' }, 'Track work, deadlines, and priorities'),
    ),
  ));

  // Filter bar
  const filterBar = Components.el('div', { class: 'search-bar' },
    Components.el('select', {
      class: 'select',
      id: 'task-status',
      onchange: (e) => { _taskState.status = e.target.value; reload(); },
    },
      Components.el('option', { value: '' }, 'All statuses'),
      Components.el('option', { value: 'pending' }, 'Pending'),
      Components.el('option', { value: 'in_progress' }, 'In progress'),
      Components.el('option', { value: 'done' }, 'Done'),
      Components.el('option', { value: 'cancelled' }, 'Cancelled'),
    ),
    Components.el('select', {
      class: 'select',
      id: 'task-priority',
      onchange: (e) => { _taskState.priority = e.target.value; reload(); },
    },
      Components.el('option', { value: '' }, 'All priorities'),
      Components.el('option', { value: 'critical' }, 'Critical'),
      Components.el('option', { value: 'high' }, 'High'),
      Components.el('option', { value: 'medium' }, 'Medium'),
      Components.el('option', { value: 'low' }, 'Low'),
    ),
    Components.el('input', {
      class: 'input',
      id: 'task-search',
      placeholder: 'Search title...',
      oninput: (e) => {
        clearTimeout(window._taskSearch);
        window._taskSearch = setTimeout(() => { _taskState.q = e.target.value; reload(); }, 300);
      },
    }),
  );
  main.appendChild(filterBar);
  // Set initial values (now that filterBar is in the DOM)
  document.getElementById('task-status').value = _taskState.status;
  document.getElementById('task-priority').value = _taskState.priority;
  document.getElementById('task-search').value = _taskState.q;

  // Banner + table container
  const banners = Components.el('div');
  main.appendChild(banners);

  const tableWrap = Components.el('div', { class: 'table-wrap' });
  main.appendChild(tableWrap);

  async function reload() {
    tableWrap.innerHTML = '';
    tableWrap.appendChild(Components.el('div', { style: { padding: '16px' } },
      Components.skeleton({ height: '40px' }),
      Components.el('div', { style: { marginTop: '8px' } }, Components.skeleton({ height: '40px' })),
    ));
    try {
      const data = await Api.get('/api/tasks', {
        query: {
          status: _taskState.status,
          priority: _taskState.priority,
          q: _taskState.q,
        },
      });
      renderTasks(banners, tableWrap, data, ctx);
    } catch (e) {
      tableWrap.innerHTML = '';
      tableWrap.appendChild(Components.emptyState({
        icon: '⚠',
        title: 'Failed to load tasks',
        desc: e.message,
      }));
    }
  }

  await reload();
};

function renderTasks(banners, wrap, d, ctx) {
  banners.innerHTML = '';
  wrap.innerHTML = '';

  // Overdue banner
  if (!_taskState.status && !_taskState.priority && (d.overdue || []).length) {
    banners.appendChild(Components.banner({
      kind: 'danger',
      title: `⚠ Overdue (${d.overdue.length})`,
      items: d.overdue.slice(0, 8).map(t => [
        Components.el('span', {
          class: 'badge ' + Fmt.priorityClass(t.priority),
        }, t.priority),
        Components.el('span', { style: { flex: 1, color: 'var(--text)' } }, t.title || '—'),
        Components.el('span', { class: 'text-muted text-sm' }, Fmt.dueLabel(t.due_at).text),
      ]),
    }));
  }
  // Due-soon banner
  if (!_taskState.status && !_taskState.priority && (d.due_soon || []).length) {
    banners.appendChild(Components.banner({
      kind: 'warn',
      title: `Due in next 7 days (${d.due_soon.length})`,
      items: d.due_soon.slice(0, 8).map(t => [
        Components.el('span', {
          class: 'badge ' + Fmt.priorityClass(t.priority),
        }, t.priority),
        Components.el('span', { style: { flex: 1, color: 'var(--text)' } }, t.title || '—'),
        Components.el('span', { class: 'text-muted text-sm' }, Fmt.dueLabel(t.due_at).text),
      ]),
    }));
  }

  if (!d.items || d.items.length === 0) {
    wrap.appendChild(Components.emptyState({
      icon: '✓',
      title: 'No tasks match',
      desc: 'Try clearing the filters above.',
    }));
    return;
  }

  // Table
  const table = Components.el('table', { class: 'data' });
  const thead = Components.el('thead', null,
    Components.el('tr', null,
      Components.el('th', null, 'Title'),
      Components.el('th', { style: { width: '90px' } }, 'Priority'),
      Components.el('th', { style: { width: '120px' } }, 'Status'),
      Components.el('th', { style: { width: '140px' } }, 'Due'),
      Components.el('th', null, 'Tags'),
      Components.el('th', { style: { width: '100px' } }, 'Created'),
    ),
  );
  const tbody = Components.el('tbody');
  for (const t of d.items) {
    const due = Fmt.dueLabel(t.due_at, t.status);
    const tr = Components.el('tr', null,
      Components.el('td', null,
        Components.el('span', { class: 'priority-stripe ' + t.priority }),
        Components.el('span', { class: 'text-strong' }, t.title || '—'),
      ),
      Components.el('td', null,
        Components.el('span', { class: 'badge ' + Fmt.priorityClass(t.priority) }, t.priority || 'medium'),
      ),
      Components.el('td', null,
        Components.el('span', { class: 'badge ' + Fmt.statusClass(t.status) }, (t.status || 'pending').replace('_', ' ')),
      ),
      Components.el('td', {
        style: { color: due.overdue ? 'var(--red)' : (due.soon ? 'var(--yellow)' : ''), fontSize: '12px' },
      }, due.text),
      Components.el('td', null,
        ...(t.tags || []).slice(0, 3).map(tg => Components.el('span', { class: 'chip' }, tg)),
      ),
      Components.el('td', { class: 'text-muted text-sm' }, Fmt.relativeTime(t.created_at)),
    );
    // Click row to show detail
    tr.style.cursor = 'pointer';
    tr.addEventListener('click', () => showTaskDetail(t));
    tbody.appendChild(tr);
  }
  table.appendChild(thead);
  table.appendChild(tbody);
  wrap.appendChild(table);
}

function showTaskDetail(t) {
  const body = Components.el('div', null,
    Components.el('div', { style: { marginBottom: '12px', display: 'flex', gap: '8px', alignItems: 'center' } },
      Components.el('span', { class: 'badge ' + Fmt.priorityClass(t.priority) }, t.priority),
      Components.el('span', { class: 'badge ' + Fmt.statusClass(t.status) }, (t.status || 'pending').replace('_', ' ')),
    ),
    Components.el('div', { class: 'card-title' }, 'Title'),
    Components.el('div', { style: { fontSize: '18px', fontWeight: 600, marginBottom: '16px' } }, t.title || '—'),
    t.description ? Components.el('div', null,
      Components.el('div', { class: 'card-title' }, 'Description'),
      Components.el('div', { class: 'text-mono', style: { whiteSpace: 'pre-wrap', marginBottom: '16px' } }, t.description),
    ) : null,
    Components.el('div', { class: 'card-title' }, 'Due'),
    Components.el('div', { style: { marginBottom: '16px' } }, Fmt.dueLabel(t.due_at, t.status).text),
    Components.el('div', { class: 'card-title' }, 'Tags'),
    Components.el('div', null,
      ...(t.tags || []).map(tg => Components.el('span', { class: 'chip' }, tg)),
    ),
    Components.el('div', { class: 'card-title', style: { marginTop: '16px' } }, 'URI'),
    Components.el('div', { class: 'text-mono', style: { fontSize: '11px', color: 'var(--muted)' } }, t.uri),
  );
  Components.modal({ title: 'Task Detail', body });
}