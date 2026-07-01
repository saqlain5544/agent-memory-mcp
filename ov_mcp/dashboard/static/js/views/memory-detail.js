// ── views/memory-detail.js ──────────────────────────────────────────────
// Single memory detail page.
// v3.0: shows epistemic_state badge + sources panel.

const MemoryDetailView = async (main, params, ctx) => {
  const uri = params.uri;
  const back = Components.el('a', {
    href: '/memories',
    class: 'link-btn',
    onclick: (e) => { e.preventDefault(); ctx.navigate('memories'); },
  }, '← Back to memories');

  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, 'Memory'),
      back,
    ),
  ));

  const wrap = Components.el('div', { class: 'card' });
  main.appendChild(wrap);
  wrap.appendChild(Components.skeleton({ height: '200px' }));

  try {
    // Fetch memory + sources in parallel (v3.0)
    const [m, sourcesRes] = await Promise.all([
      Api.get('/api/memory/' + encodeURIComponent(uri)),
      Api.get('/api/memory/' + encodeURIComponent(uri) + '/sources').catch(() => ({ items: [], total: 0 })),
    ]);
    wrap.innerHTML = '';
    if (m.error) {
      wrap.appendChild(Components.el('div', { style: { color: 'var(--red)' } },
        `Error: ${Components.esc(m.detail || m.error)}`,
      ));
      return;
    }
    renderMemory(wrap, m, sourcesRes.items || []);
  } catch (e) {
    wrap.innerHTML = '';
    wrap.appendChild(Components.el('div', { style: { color: 'var(--red)' } },
      `Failed to load: ${Components.esc(e.message)}`,
    ));
  }
};

function renderMemory(wrap, m, sources) {
  // ── Header row: category badge + epistemic_state badge ──
  const headerRow = Components.el('div', { style: { marginBottom: '16px', display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' } });
  headerRow.appendChild(Components.el('span', { class: 'badge ' + Fmt.categoryClass(m.category) }, m.category));
  if (m.epistemic_state) {
    headerRow.appendChild(Components.el('span', { class: 'badge epistemic-' + m.epistemic_state },
      m.epistemic_state.replace('_', ' ')));
  }
  if (m.confidence !== undefined) {
    headerRow.appendChild(Components.el('span', { class: 'badge cat-fact', title: 'Confidence score' },
      `conf ${(m.confidence || 0).toFixed(2)}`));
  }
  wrap.appendChild(headerRow);

  // ── Content ──
  wrap.appendChild(Components.el('div', { class: 'card-title' }, 'Content'));
  wrap.appendChild(Components.el('div', { class: 'code-block' }, m.content || ''));

  // ── Tags ──
  if ((m.tags || []).length > 0) {
    wrap.appendChild(Components.el('div', { class: 'card-title', style: { marginTop: '16px' } }, 'Tags'));
    wrap.appendChild(Components.el('div', null, ...(m.tags || []).map(t =>
      Components.el('span', { class: 'chip' }, t),
    )));
  }

  // ── Sources (v3.0) ──
  if (sources.length > 0) {
    wrap.appendChild(Components.el('div', { class: 'card-title', style: { marginTop: '16px' } },
      `Sources (${sources.length})`));
    const sourcesList = Components.el('div', { class: 'sources-list' });
    for (const s of sources) {
      const card = Components.el('div', { class: 'source-card' },
        Components.el('div', { class: 'source-card-header' },
          Components.el('span', { class: 'badge cat-fact' }, s.relation || 'cites'),
          Components.el('a', {
            href: '/source/' + encodeURIComponent(s.source_uri),
            class: 'link-btn',
            onclick: (e) => { e.preventDefault(); ctx.navigate('source', s.source_uri); },
          }, s.title || s.source_uri),
        ),
        Components.el('div', { class: 'text-muted text-sm' },
          `${s.content_type || 'text'} · ${s.byte_size || '?'} bytes` +
          (s.url ? ` · ${s.url}` : '')),
      );
      sourcesList.appendChild(card);
    }
    wrap.appendChild(sourcesList);
  } else if (m.epistemic_state === 'fact') {
    // A 'fact' memory with no sources listed — this is unusual; flag it.
    wrap.appendChild(Components.el('div', { class: 'card-title', style: { marginTop: '16px' } },
      'Sources'));
    wrap.appendChild(Components.el('div', { style: { color: 'var(--yellow)', fontSize: '12px' } },
      'No sources listed — epistemic_state=fact without source grounding is unusual.'));
  }

  // ── Metadata ──
  wrap.appendChild(Components.el('div', { class: 'card-title', style: { marginTop: '16px' } }, 'Metadata'));
  wrap.appendChild(Components.el('div', { style: { fontSize: '12px', color: 'var(--muted)' } },
    `Confidence: ${(m.confidence || 0).toFixed(2)} | ` +
    `Recalls: ${m.recall_count || 0} | ` +
    `Created: ${Fmt.relativeTime(m.created_at)}` +
    (m.last_recalled_at ? ` | Last recalled: ${Fmt.relativeTime(m.last_recalled_at)}` : ''),
  ));

  // ── URI ──
  wrap.appendChild(Components.el('div', { class: 'card-title', style: { marginTop: '16px' } }, 'URI'));
  wrap.appendChild(Components.el('div', { class: 'text-mono', style: { fontSize: '11px', color: 'var(--muted)', wordBreak: 'break-all' } }, m.uri));
}