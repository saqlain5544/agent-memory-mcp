// ── toast.js ────────────────────────────────────────────────────────────
// Minimal toast notification system. Auto-dismiss after 3.5s.

const Toast = (() => {
  let host;

  function ensureHost() {
    if (host) return host;
    host = document.createElement('div');
    host.className = 'toast-host';
    document.body.appendChild(host);
    return host;
  }

  function show(message, kind = 'info', { duration = 3500 } = {}) {
    const h = ensureHost();
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    const icon = { success: '✓', error: '✗', warn: '⚠', info: 'ⓘ' }[kind] || 'ⓘ';
    el.innerHTML = `<span style="opacity:0.6">${icon}</span><span>${escape(message)}</span>`;
    h.appendChild(el);
    setTimeout(() => {
      el.classList.add('leaving');
      setTimeout(() => el.remove(), 220);
    }, duration);
    return el;
  }

  function escape(s) {
    const d = document.createElement('div');
    d.textContent = String(s ?? '');
    return d.innerHTML;
  }

  return {
    success: (msg, opts) => show(msg, 'success', opts),
    error:   (msg, opts) => show(msg, 'error',   opts),
    warn:    (msg, opts) => show(msg, 'warn',    opts),
    info:    (msg, opts) => show(msg, 'info',    opts),
  };
})();