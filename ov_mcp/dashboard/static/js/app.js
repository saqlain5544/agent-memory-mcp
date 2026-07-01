// ── app.js ──────────────────────────────────────────────────────────────
// Main application: routing, sidebar, top bar, keyboard shortcuts.

const App = (() => {
  // ── Route table ──────────────────────────────────────────────────────
  const ROUTES = [
    { id: 'overview', title: 'Overview', icon: '◆', section: 'Workspace',
      view: (m, p, ctx) => OverviewView(m, p, ctx) },
    { id: 'memories', title: 'Memories', icon: '🧠', section: 'Workspace',
      view: (m, p, ctx) => MemoriesView(m, p, ctx) },
    { id: 'tasks', title: 'Tasks', icon: '☐', section: 'Workspace',
      view: (m, p, ctx) => TasksView(m, p, ctx) },

    { id: 'skills', title: 'Skills', icon: '🛠', section: 'Knowledge',
      view: (m, p, ctx) => SkillsView(m, p, ctx) },
    { id: 'bookmarks', title: 'Bookmarks', icon: '🔖', section: 'Knowledge',
      view: (m, p, ctx) => BookmarksView(m, p, ctx) },
    { id: 'snippets', title: 'Snippets', icon: '📋', section: 'Knowledge',
      view: (m, p, ctx) => SnippetsView(m, p, ctx) },
    { id: 'decisions', title: 'Decisions', icon: '⚖', section: 'Knowledge',
      view: (m, p, ctx) => DecisionsView(m, p, ctx) },

    { id: 'memory', title: 'Memory', hidden: true,
      view: (m, p, ctx) => MemoryDetailView(m, p, ctx) },

    { id: 'sources', title: 'Sources', icon: '📄', section: 'Knowledge',
      view: (m, p, ctx) => SourcesView(m, p, ctx) },
    { id: 'source', title: 'Source', hidden: true,
      view: (m, p, ctx) => SourceDetailView(m, p, ctx) },
    { id: 'system-index', title: 'System Index', icon: '📋', section: 'System',
      view: (m, p, ctx) => SystemIndexView(m, p, ctx) },

    { id: 'llm', title: 'LLM', icon: '⚡', section: 'System',
      view: (m, p, ctx) => LLMView(m, p, ctx) },
    { id: 'settings', title: 'Settings', icon: '⚙', section: 'System',
      view: (m, p, ctx) => SettingsView(m, p, ctx) },
  ];

  let currentRoute = { id: 'overview' };
  const ctx = {
    navigate: navigateTo,
    updateHealth: () => {},
  };

  // ── Init ─────────────────────────────────────────────────────────────
  function init() {
    buildLayout();
    SearchPalette.init({ onNav: navigateTo });
    bindGlobalKeys();
    setTheme(loadTheme());
    const r = parseRouteFromUrl();
    navigateTo(r.id, r.params && r.params.uri);
  }

  function parseRouteFromUrl() {
    let p = location.pathname.replace(/\/$/, '').slice(1);
    if (!p || p === '') return { id: 'overview' };
    // Multi-segment routes with path params
    if (p.startsWith('memory/')) {
      return { id: 'memory', params: { uri: decodeURIComponent(p.slice(7)) } };
    }
    if (p.startsWith('source/')) {
      return { id: 'source', params: { uri: decodeURIComponent(p.slice(7)) } };
    }
    if (p === 'static') return { id: 'overview' }; // avoid matching static/
    if (ROUTES.find(r => r.id === p)) return { id: p };
    return { id: 'overview' };
  }

  // ── Layout: sidebar + topbar + main ─────────────────────────────────
  function buildLayout() {
    document.body.innerHTML = '';
    const app = document.createElement('div');
    app.className = 'app';

    // Sidebar
    const sidebar = document.createElement('aside');
    sidebar.className = 'sidebar';
    sidebar.appendChild(el('div', { class: 'sidebar-brand' }, '🧠 Agent-Memory'));

    // Group routes by section
    const sections = {};
    for (const r of ROUTES.filter(r => !r.hidden)) {
      const s = r.section || 'Other';
      if (!sections[s]) sections[s] = [];
      sections[s].push(r);
    }
    for (const [sectionName, routes] of Object.entries(sections)) {
      const sec = el('div', { class: 'sidebar-section' });
      sec.appendChild(el('div', { class: 'sidebar-section-label' }, sectionName));
      for (const r of routes) {
        const link = el('a', {
          class: 'sidebar-link',
          'data-route': r.id,
          href: '/' + r.id,
          onclick: (e) => { e.preventDefault(); navigateTo(r.id); },
        },
          el('span', { class: 'icon' }, r.icon),
          el('span', null, r.title),
        );
        sec.appendChild(link);
      }
      sidebar.appendChild(sec);
    }
    sidebar.appendChild(el('div', { class: 'sidebar-footer' }, 'v1 · port 7861'));
    app.appendChild(sidebar);

    // Top bar
    const topbar = el('header', { class: 'topbar' });
    const searchTrigger = el('button', {
      class: 'search-trigger',
      onclick: () => SearchPalette.open(),
    },
      el('span', null, '🔍 Search...'),
      el('span', { class: 'kbd' }, '⌘K'),
    );
    topbar.appendChild(searchTrigger);

    topbar.appendChild(el('div', { class: 'topbar-spacer' }));

    const healthPill = el('span', { class: 'health-pill', id: 'health-pill' },
      el('span', { class: 'dot' }),
      el('span', { id: 'health-text' }, '—'),
    );
    topbar.appendChild(healthPill);

    const themeBtn = el('button', {
      class: 'topbar-btn',
      title: 'Toggle theme',
      onclick: toggleTheme,
    }, '☼');
    topbar.appendChild(themeBtn);

    app.appendChild(topbar);

    // Main
    const main = el('main', { id: 'main' });
    app.appendChild(main);

    document.body.appendChild(app);

    // Health updater hook
    ctx.updateHealth = (data) => {
      const pill = document.getElementById('health-pill');
      const text = document.getElementById('health-text');
      if (!pill || !text) return;
      pill.className = 'health-pill ' + (data.health === 'ok' ? 'ok' : 'warn');
      text.textContent = data.health || '—';
    };
  }

  // ── Navigation ───────────────────────────────────────────────────────
  function navigateTo(id, uri) {
    if (id === 'memory' && uri) {
      history.pushState({ page: 'memory', uri }, '', '/memory/' + encodeURIComponent(uri));
      renderRoute('memory', { uri });
    } else if (id === 'source' && uri) {
      history.pushState({ page: 'source', uri }, '', '/source/' + encodeURIComponent(uri));
      renderRoute('source', { uri });
    } else {
      history.pushState({ page: id }, '', '/' + id);
      renderRoute(id, {});
    }
  }

  async function renderRoute(id, params) {
    currentRoute = { id, params };
    // Highlight sidebar
    document.querySelectorAll('.sidebar-link').forEach(l => {
      l.classList.toggle('active', l.dataset.route === id);
    });

    const route = ROUTES.find(r => r.id === id);
    const main = document.getElementById('main');
    if (!main) return;
    main.innerHTML = '';
    if (!route) {
      main.appendChild(Components.emptyState({
        icon: '?',
        title: 'Unknown route',
        desc: id,
      }));
      return;
    }
    document.title = `${route.title} · Agent-Memory`;
    try {
      await route.view(main, params, ctx);
    } catch (e) {
      console.error(e);
      main.appendChild(Components.emptyState({
        icon: '✗',
        title: 'View error',
        desc: e.message,
      }));
    }
  }

  // ── Theme ────────────────────────────────────────────────────────────
  function loadTheme() {
    return localStorage.getItem('theme') || 'dark';
  }
  function setTheme(t) {
    document.documentElement.setAttribute('data-theme', t);
    localStorage.setItem('theme', t);
  }
  function toggleTheme() {
    const cur = document.documentElement.getAttribute('data-theme') || 'dark';
    setTheme(cur === 'dark' ? 'light' : 'dark');
  }

  // ── Global keyboard shortcuts ───────────────────────────────────────
  function bindGlobalKeys() {
    let pending = null;
    let pendingTimer = null;

    document.addEventListener('keydown', (e) => {
      // Skip if typing in an input/textarea
      const tag = (e.target.tagName || '').toLowerCase();
      if (['input', 'textarea', 'select'].includes(tag)) {
        if (e.key === 'Escape') e.target.blur();
        return;
      }

      // Cmd/Ctrl-K: open palette
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        SearchPalette.open();
        return;
      }
      // / : open palette
      if (e.key === '/') {
        e.preventDefault();
        SearchPalette.open();
        return;
      }
      // g then x: go to route
      if (e.key === 'g') {
        pending = 'g';
        clearTimeout(pendingTimer);
        pendingTimer = setTimeout(() => { pending = null; }, 1000);
        return;
      }
      if (pending === 'g') {
        const map = { o: 'overview', m: 'memories', t: 'tasks', s: 'skills', b: 'bookmarks', n: 'snippets', d: 'decisions', l: 'llm', ',': 'settings' };
        if (map[e.key]) {
          e.preventDefault();
          navigateTo(map[e.key]);
        }
        pending = null;
        clearTimeout(pendingTimer);
      }
    });
  }

  // Browser back/forward
  window.addEventListener('popstate', () => {
    const r = parseRouteFromUrl();
    renderRoute(r.id, r.params || {});
  });

  // Helper — el() duplicates Components.el for layout
  function el(tag, attrs, ...children) {
    return Components.el(tag, attrs, ...children);
  }

  return { init };
})();

document.addEventListener('DOMContentLoaded', () => App.init());