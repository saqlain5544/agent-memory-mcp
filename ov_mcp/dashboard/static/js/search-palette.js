// ── search-palette.js ───────────────────────────────────────────────────
// Cmd-K / Ctrl-K palette. Opens overlay, runs /api/search, navigates on click.

const SearchPalette = (() => {
  let host, input, results, focusedIndex = -1, lastResults = [];
  let onNavigate = () => {};

  const SYSTEM_ICON = {
    memory: '🧠', skill: '🛠', bookmark: '🔖', snippet: '📋', decision: '⚖',
  };

  function init({ onNav } = {}) {
    onNavigate = onNav || onNavigate;

    host = document.createElement('div');
    host.className = 'palette-host';
    host.innerHTML = `
      <div class="palette">
        <input class="palette-input" placeholder="Search across all systems..." autocomplete="off" spellcheck="false">
        <div class="palette-results"></div>
        <div class="palette-hint">
          <span><span class="kbd">↑↓</span> navigate</span>
          <span><span class="kbd">↵</span> open</span>
          <span><span class="kbd">esc</span> close</span>
        </div>
      </div>
    `;
    document.body.appendChild(host);
    input = host.querySelector('.palette-input');
    results = host.querySelector('.palette-results');

    let timer;
    input.addEventListener('input', () => {
      clearTimeout(timer);
      timer = setTimeout(runSearch, 200);
    });
    input.addEventListener('keydown', handleKey);

    host.addEventListener('click', (e) => {
      if (e.target === host) close();
    });
  }

  function open() {
    if (!host) init();
    host.classList.add('open');
    setTimeout(() => input.focus(), 50);
    focusedIndex = -1;
  }

  function close() {
    if (host) host.classList.remove('open');
    if (input) input.value = '';
    if (results) results.innerHTML = '';
    focusedIndex = -1;
    lastResults = [];
  }

  async function runSearch() {
    const q = input.value.trim();
    if (!q || q.length < 2) {
      results.innerHTML = '<div class="palette-empty">Type 2+ characters to search</div>';
      return;
    }
    try {
      const data = await Api.get('/api/search', { query: { q, limit: 12 } });
      lastResults = data.results || [];
      render();
    } catch (e) {
      results.innerHTML = `<div class="palette-empty">Error: ${Components.esc(e.message)}</div>`;
    }
  }

  function render() {
    if (lastResults.length === 0) {
      results.innerHTML = `<div class="palette-empty">No results for "${Components.esc(input.value.trim())}"</div>`;
      return;
    }
    results.innerHTML = '';
    lastResults.forEach((item, i) => {
      const icon = SYSTEM_ICON[item.system] || '•';
      const text = (item.text || item.title || item.name || '').substring(0, 100);
      const sub = item.category || (item.triggers && item.triggers[0]) || item.uri || '';
      const row = document.createElement('div');
      row.className = 'palette-item' + (i === focusedIndex ? ' focused' : '');
      row.innerHTML = `
        <span class="icon">${icon}</span>
        <span class="badge ${item.category ? 'cat-' + item.category : ''}">${item.system}</span>
        <span class="text">${Components.esc(text)}</span>
        <span class="chip">${Components.esc(sub)}</span>
      `;
      row.addEventListener('click', () => activate(item));
      row.addEventListener('mouseenter', () => {
        focusedIndex = i;
        updateFocus();
      });
      results.appendChild(row);
    });
  }

  function updateFocus() {
    results.querySelectorAll('.palette-item').forEach((el, i) => {
      el.classList.toggle('focused', i === focusedIndex);
    });
    const focused = results.querySelector('.palette-item.focused');
    if (focused) focused.scrollIntoView({ block: 'nearest' });
  }

  function activate(item) {
    if (item.system === 'memory' && item.uri) {
      onNavigate('memory', item.uri);
    } else if (item.system === 'bookmark' && item.url) {
      window.open(item.url, '_blank');
      return;
    } else if (item.system === 'skill') {
      onNavigate('skills');
    } else if (item.system === 'snippet') {
      onNavigate('snippets');
    } else if (item.system === 'decision') {
      onNavigate('decisions');
    }
    close();
  }

  function handleKey(e) {
    if (e.key === 'Escape') { e.preventDefault(); close(); }
    else if (e.key === 'ArrowDown') { e.preventDefault(); focusedIndex = Math.min(focusedIndex + 1, lastResults.length - 1); updateFocus(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); focusedIndex = Math.max(focusedIndex - 1, 0); updateFocus(); }
    else if (e.key === 'Enter') {
      e.preventDefault();
      if (focusedIndex >= 0 && lastResults[focusedIndex]) activate(lastResults[focusedIndex]);
    }
  }

  return { init, open, close };
})();