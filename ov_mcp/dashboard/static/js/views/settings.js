// ── views/settings.js ───────────────────────────────────────────────────
// Settings page: read+write config values from /api/settings.

const SettingsView = async (main, params, ctx) => {
  main.appendChild(Components.el('div', { class: 'page-header' },
    Components.el('div', null,
      Components.el('div', { class: 'page-title' }, 'Settings'),
      Components.el('div', { class: 'page-subtitle' }, 'Tune the memory stack at runtime'),
    ),
  ));

  const wrap = Components.el('div', { class: 'card' });
  main.appendChild(wrap);
  wrap.appendChild(Components.skeleton({ height: '200px' }));

  try {
    const d = await Api.get('/api/settings');
    wrap.innerHTML = '';
    renderSettings(wrap, d.settings || {});
  } catch (e) {
    wrap.innerHTML = '';
    wrap.appendChild(Components.el('div', { style: { color: 'var(--red)' } },
      `Failed to load settings: ${Components.esc(e.message)}`,
    ));
  }
};

function renderSettings(wrap, settings) {
  const entries = Object.entries(settings);
  if (entries.length === 0) {
    wrap.appendChild(Components.emptyState({
      icon: '⚙',
      title: 'No settings configured',
    }));
    return;
  }
  for (const [key, value] of entries) {
    const row = Components.el('div', { class: 'flex items-center gap-3', style: { padding: '12px 0', borderBottom: '1px solid var(--border)' } },
      Components.el('div', { style: { width: '220px', fontWeight: 600, fontSize: '13px' } }, key),
      Components.el('input', {
        class: 'input',
        value: String(value),
        style: { width: '180px' },
        id: 'set-' + key,
        type: typeof value === 'number' ? 'number' : 'text',
      }),
      Components.el('span', { class: 'text-muted text-sm', style: { width: '80px' } }, typeof value),
      Components.el('button', {
        class: 'btn btn-primary',
        onclick: () => saveSetting(key),
      }, 'Save'),
    );
    wrap.appendChild(row);
  }
}

async function saveSetting(key) {
  const input = document.getElementById('set-' + key);
  if (!input) return;
  try {
    const r = await Api.post('/api/settings', { key, value: input.value });
    if (r.error) {
      Toast.error(`Save failed: ${r.detail || r.error}`);
    } else {
      Toast.success(`Saved ${key} = ${r.value}`);
    }
  } catch (e) {
    Toast.error(`Save failed: ${e.message}`);
  }
}