// ── views/llm.js ────────────────────────────────────────────────────────
// LLM health page: model info, call stats, per-function breakdown.

const LLMView = async (main, params, ctx) => {
  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, 'LLM Health'),
      Components.el('div', { class: 'page-subtitle' }, 'Local model stats for the agent-memory enrichment pipeline'),
    ),
  ));

  const wrap = Components.el('div');
  main.appendChild(wrap);
  wrap.appendChild(Components.skeleton({ height: '200px' }));

  try {
    const d = await Api.get('/api/llm');
    wrap.innerHTML = '';
    renderLLM(wrap, d);
  } catch (e) {
    wrap.innerHTML = '';
    wrap.appendChild(Components.emptyState({ icon: '⚠', title: 'Failed', desc: e.message }));
  }
};

function renderLLM(wrap, d) {
  const ok = d.available;
  wrap.appendChild(Components.statsGrid([
    { label: 'Model', value: d.model || 'none', sub: ok ? 'available' : 'not loaded' },
    { label: 'Available', value: ok ? '✓ Yes' : '✗ No', sub: ok ? '' : 'lazy-load on first save' },
    { label: 'Total Calls', value: d.calls || 0 },
    { label: 'Failures', value: d.failures || 0, alert: d.failures > 0 ? 'warn' : null },
    { label: 'Success Rate', value: ((d.success_rate || 0) * 100).toFixed(1) + '%' },
    { label: 'Avg Latency', value: (d.avg_latency_ms || 0) + 'ms' },
    { label: 'Last Latency', value: (d.last_latency_ms || 0) + 'ms' },
    { label: 'Load Time', value: (d.load_time_ms || 0) + 'ms', sub: 'first init' },
  ]));

  if (d.per_func) {
    const funcEntries = Object.entries(d.per_func);
    if (funcEntries.length > 0) {
      wrap.appendChild(Components.el('div', { class: 'section-header' },
        Components.el('div', { class: 'section-title' }, 'Per-Function Breakdown'),
      ));
      const tableWrap = Components.el('div', { class: 'table-wrap' });
      const table = Components.el('table', { class: 'data' });
      const thead = Components.el('thead', null,
        Components.el('tr', null,
          Components.el('th', null, 'Function'),
          Components.el('th', { style: { width: '100px' } }, 'Calls'),
          Components.el('th', { style: { width: '100px' } }, 'Avg ms'),
          Components.el('th', { style: { width: '100px' } }, 'Failures'),
        ),
      );
      const tbody = Components.el('tbody');
      funcEntries.sort((a, b) => b[1].calls - a[1].calls).forEach(([fn, stats]) => {
        tbody.appendChild(Components.el('tr', null,
          Components.el('td', { class: 'mono' }, fn),
          Components.el('td', null, stats.calls),
          Components.el('td', null, stats.avg_ms),
          Components.el('td', null, stats.failures || 0),
        ));
      });
      table.appendChild(thead);
      table.appendChild(tbody);
      tableWrap.appendChild(table);
      wrap.appendChild(tableWrap);
    }
  }
}