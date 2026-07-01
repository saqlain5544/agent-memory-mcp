// ── views/system-index.js ──────────────────────────────────────────────
// v3.0 System Index page: lightweight catalog the LLM reads at session
// start. Shows per-bucket summaries + top items.

const SystemIndexView = async (main, params, ctx) => {
  // Header with rebuild action
  const headerRow = Components.el('div', { class: 'page-header' });
  headerRow.appendChild(Components.el('div', null,
    Components.el('div', { class: 'page-title' }, 'System Index'),
    Components.el('div', { class: 'page-subtitle' },
      'Lightweight catalog the LLM reads at session start. One row per (category, epistemic_state) bucket.'),
  ));
  const rebuildBtn = Components.el('button', {
    class: 'btn',
    onclick: async () => {
      rebuildBtn.textContent = 'Rebuilding...';
      rebuildBtn.disabled = true;
      try {
        await Api.post('/api/system-index/rebuild', {});
        Toast.success('Index rebuilt');
        await reload();
      } catch (e) {
        Toast.error('Rebuild failed: ' + e.message);
      } finally {
        rebuildBtn.textContent = 'Rebuild';
        rebuildBtn.disabled = false;
      }
    },
  }, 'Rebuild');
  headerRow.appendChild(rebuildBtn);
  main.appendChild(headerRow);

  const wrap = Components.el('div');
  main.appendChild(wrap);
  wrap.appendChild(Components.skeleton({ height: '300px' }));

  async function reload() {
    wrap.innerHTML = '';
    wrap.appendChild(Components.skeleton({ height: '300px' }));
    try {
      const data = await Api.get('/api/system-index');
      renderIndex(wrap, data, ctx);
    } catch (e) {
      wrap.innerHTML = '';
      wrap.appendChild(Components.emptyState({ icon: '⚠', title: 'Failed to load', desc: e.message }));
    }
  }

  await reload();
};

function renderIndex(wrap, d, ctx) {
  wrap.innerHTML = '';

  // Status banner
  const stale = d.stale;
  const msSince = d.ms_since_rebuild || 0;
  const ageLabel = formatAge(msSince);
  const statusBanner = Components.el('div', {
    class: 'banner ' + (stale ? 'warn' : 'info'),
    style: { marginBottom: '16px' },
  },
    Components.el('div', { class: 'banner-title' },
      stale ? '⚠ Index is stale' : '✓ Index fresh',
      ` · rebuilt ${ageLabel} ago (${d.trigger || 'manual'})`,
    ),
    Components.el('div', { class: 'text-sm', style: { marginTop: '4px' } },
      `Last rebuilt: ${new Date((d.generated_at || 0) * 1000).toLocaleString()}`),
  );
  wrap.appendChild(statusBanner);

  // No buckets
  if (!d.buckets || d.buckets.length === 0) {
    wrap.appendChild(Components.emptyState({
      icon: '📋',
      title: 'Index empty',
      desc: 'No active memories to index yet. Save a memory to populate the catalog.',
    }));
    return;
  }

  // Group buckets by category for cleaner rendering
  const byCategory = {};
  for (const b of d.buckets) {
    if (!byCategory[b.category]) byCategory[b.category] = [];
    byCategory[b.category].push(b);
  }

  // Render each category group
  for (const [category, buckets] of Object.entries(byCategory)) {
    const section = Components.el('div', { style: { marginBottom: '24px' } });
    section.appendChild(Components.el('div', { class: 'section-header' },
      Components.el('div', { class: 'section-title' }, category),
    ));

    for (const b of buckets) {
      const bucketCard = Components.el('div', { class: 'card', style: { marginBottom: '12px' } },
        Components.el('div', { style: { display: 'flex', gap: '8px', alignItems: 'center', marginBottom: '8px' } },
          Components.el('span', { class: 'badge cat-' + (category === 'memory' ? 'insight' : 'fact') },
            category.split('/')[0]),
          Components.el('span', { class: 'badge epistemic-' + b.epistemic_state },
            b.epistemic_state.replace('_', ' ')),
          Components.el('span', { class: 'text-muted text-sm' }, `${b.total_count} total`),
        ),
        Components.el('div', { style: { fontSize: '13px', marginBottom: '12px' } },
          b.summary,
        ),
      );

      if (b.top_items && b.top_items.length > 0) {
        const list = Components.el('div', { style: { borderTop: '1px solid var(--border)', paddingTop: '8px' } });
        for (const item of b.top_items.slice(0, 10)) {
          const row = Components.el('div', { style: { padding: '4px 0', display: 'flex', gap: '8px', alignItems: 'center', fontSize: '12px' } },
            Components.el('span', { class: 'text-muted text-mono' },
              `conf ${(item.confidence || 0).toFixed(2)}`),
            Components.el('span', { class: 'text-muted text-mono' }, `×${item.recalls || 0}`),
            Components.el('a', {
              href: '/memory/' + encodeURIComponent(item.uri),
              class: 'link-btn',
              style: { flex: 1 },
              onclick: (e) => { e.preventDefault(); ctx.navigate('memory', item.uri); },
            }, item.title || item.uri),
          );
          list.appendChild(row);
        }
        bucketCard.appendChild(list);
      }

      section.appendChild(bucketCard);
    }

    wrap.appendChild(section);
  }
}

function formatAge(ms) {
  if (ms < 1000) return `${ms}ms`;
  const sec = Math.floor(ms / 1000);
  if (sec < 60) return `${sec}s`;
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min}m`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr}h`;
  return `${Math.floor(hr / 24)}d`;
}