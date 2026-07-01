// ── views/sources.js ───────────────────────────────────────────────────
// v3.0 Sources page: list of immutable provenance documents.
// Two views:
//   - list: paginated table with title, content_type, byte_size, ingested_at
//   - detail (source): full content + metadata panel
//
// Click a source title in the list to navigate to detail.

const SourcesView = async (main, params, ctx) => {
  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, 'Sources'),
      Components.el('div', { class: 'page-subtitle' },
        'Immutable provenance documents that memories cite. Append-only — modify by archiving + re-saving.'),
    ),
  ));

  // Filter bar
  const filterBar = Components.el('div', { class: 'search-bar' },
    Components.el('input', {
      class: 'input',
      placeholder: 'Search sources...',
      id: 'source-search',
    }),
  );
  main.appendChild(filterBar);

  const wrap = Components.el('div', { class: 'table-wrap' });
  main.appendChild(wrap);
  wrap.appendChild(Components.skeleton({ height: '200px' }));

  let timer;
  filterBar.querySelector('#source-search').addEventListener('input', (e) => {
    clearTimeout(timer);
    timer = setTimeout(reload, 300);
  });

  async function reload() {
    const q = filterBar.querySelector('#source-search').value || '';
    wrap.innerHTML = '';
    wrap.appendChild(Components.skeleton({ height: '200px' }));
    try {
      let data;
      if (q) {
        data = await Api.get('/api/sources', { query: { q, limit: 50 } });
      } else {
        data = await Api.get('/api/sources', { query: { limit: 50 } });
      }
      renderSources(wrap, data, ctx);
    } catch (e) {
      wrap.innerHTML = '';
      wrap.appendChild(Components.emptyState({ icon: '⚠', title: 'Failed to load', desc: e.message }));
    }
  }

  await reload();
};

function renderSources(wrap, d, ctx) {
  wrap.innerHTML = '';
  if (!d.items || d.items.length === 0) {
    wrap.appendChild(Components.emptyState({
      icon: '📄',
      title: 'No sources yet',
      desc: 'Use source_save to ingest source documents. Memories can then cite them via the sources= parameter.',
    }));
    return;
  }

  const table = Components.el('table', { class: 'data' });
  const thead = Components.el('thead', null,
    Components.el('tr', null,
      Components.el('th', null, 'Title'),
      Components.el('th', { style: { width: '120px' } }, 'Type'),
      Components.el('th', { style: { width: '100px' } }, 'Size'),
      Components.el('th', { style: { width: '140px' } }, 'Ingested'),
      Components.el('th', { style: { width: '90px' } }, 'Views'),
      Components.el('th', { style: { width: '90px' } }, 'Archived'),
    ),
  );
  const tbody = Components.el('tbody');
  for (const s of d.items) {
    const tr = Components.el('tr', null,
      Components.el('td', null,
        Components.el('a', {
          href: '/source/' + encodeURIComponent(s.uri),
          class: 'text-strong',
          onclick: (e) => { e.preventDefault(); ctx.navigate('source', s.uri); },
        }, s.title || s.uri),
        s.url ? Components.el('div', { class: 'text-mono', style: { fontSize: '11px', color: 'var(--muted)' } },
          s.url.substring(0, 60)) : null,
      ),
      Components.el('td', null,
        Components.el('span', { class: 'chip' }, s.content_type || 'text'),
      ),
      Components.el('td', { class: 'text-mono' }, formatBytes(s.byte_size || 0)),
      Components.el('td', { class: 'text-muted text-sm' }, Fmt.relativeTime(s.ingested_at)),
      Components.el('td', { class: 'text-muted' }, s.view_count || 0),
      Components.el('td', null,
        s.archived ? Components.el('span', { class: 'badge cat-error' }, 'archived') : '',
      ),
    );
    tr.style.cursor = 'pointer';
    tbody.appendChild(tr);
  }
  table.appendChild(thead);
  table.appendChild(tbody);
  wrap.appendChild(table);
  wrap.appendChild(Components.el('div', { style: { padding: '12px', fontSize: '12px', color: 'var(--muted)' } },
    `${d.total} total`,
  ));
}

// ── Source detail (single source view) ──
const SourceDetailView = async (main, params, ctx) => {
  const uri = decodeURIComponent(params.uri);
  const back = Components.el('a', {
    href: '/sources',
    class: 'link-btn',
    onclick: (e) => { e.preventDefault(); ctx.navigate('sources'); },
  }, '← Back to sources');

  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, 'Source'),
      back,
    ),
  ));

  const wrap = Components.el('div', { class: 'card' });
  main.appendChild(wrap);
  wrap.appendChild(Components.skeleton({ height: '300px' }));

  try {
    const r = await Api.get('/api/source/' + encodeURIComponent(uri));
    wrap.innerHTML = '';
    if (!r.found) {
      wrap.appendChild(Components.el('div', { style: { color: 'var(--red)' } },
        `Source not found: ${Components.esc(uri)}`));
      return;
    }
    renderSourceDetail(wrap, r);
  } catch (e) {
    wrap.innerHTML = '';
    wrap.appendChild(Components.el('div', { style: { color: 'var(--red)' } },
      `Failed to load: ${Components.esc(e.message)}`));
  }
};

function renderSourceDetail(wrap, r) {
  // Header
  const header = Components.el('div', { style: { marginBottom: '16px' } },
    Components.el('div', { style: { fontSize: '20px', fontWeight: 600, marginBottom: '8px' } },
      r.title || r.uri));
  if (r.url) {
    header.appendChild(Components.el('div', null,
      Components.el('a', { href: r.url, target: '_blank', rel: 'noopener', class: 'text-mono' }, r.url)));
  }
  wrap.appendChild(header);

  // Meta row
  const meta = Components.el('div', { style: { marginBottom: '16px', display: 'flex', gap: '8px', flexWrap: 'wrap' } },
    Components.el('span', { class: 'chip' }, r.content_type),
    Components.el('span', { class: 'badge cat-fact' }, formatBytes(r.byte_size)),
    Components.el('span', { class: 'text-muted text-sm' }, `ingested ${Fmt.relativeTime(r.ingested_at)} by ${r.ingested_by || 'unknown'}`),
    Components.el('span', { class: 'text-muted text-sm' }, `viewed ${r.view_count || 0}x`),
  );
  wrap.appendChild(meta);

  // Content hash (for dedup reference)
  wrap.appendChild(Components.el('div', { class: 'card-title' }, 'Content Hash'));
  wrap.appendChild(Components.el('div', { class: 'text-mono', style: { fontSize: '11px', color: 'var(--muted)', wordBreak: 'break-all' } },
    r.content_hash));

  // Body
  wrap.appendChild(Components.el('div', { class: 'card-title', style: { marginTop: '16px' } }, 'Content'));
  wrap.appendChild(Components.el('div', { class: 'code-block', style: { whiteSpace: 'pre-wrap' } }, r.content || ''));

  // Metadata
  if (r.metadata && Object.keys(r.metadata).length > 0) {
    wrap.appendChild(Components.el('div', { class: 'card-title', style: { marginTop: '16px' } }, 'Metadata'));
    wrap.appendChild(Components.el('div', { class: 'code-block' }, JSON.stringify(r.metadata, null, 2)));
  }

  // URI
  wrap.appendChild(Components.el('div', { class: 'card-title', style: { marginTop: '16px' } }, 'URI'));
  wrap.appendChild(Components.el('div', { class: 'text-mono', style: { fontSize: '11px', color: 'var(--muted)', wordBreak: 'break-all' } }, r.uri));
}

function formatBytes(b) {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(2)} MB`;
}