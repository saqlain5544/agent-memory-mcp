// ── format.js ───────────────────────────────────────────────────────────
// Date/time formatting + shared view helpers.

const Fmt = (() => {
  function relativeTime(ts) {
    if (!ts) return '—';
    const d = new Date(ts * 1000);
    const now = Date.now();
    const diffSec = Math.floor((now - d.getTime()) / 1000);
    const abs = d.toLocaleString([], { month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit' });
    if (diffSec < 5) return 'just now';
    if (diffSec < 60) return `${diffSec}s ago`;
    if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
    if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
    if (diffSec < 7 * 86400) return `${Math.floor(diffSec / 86400)}d ago`;
    return abs;
  }

  function dueLabel(dueAt, status) {
    if (!dueAt) return { text: '—', overdue: false, soon: false };
    const now = Date.now();
    const due = dueAt * 1000;
    const diffDays = (due - now) / 86400000;
    if (status === 'done' || status === 'cancelled') {
      return { text: relativeTime(dueAt), overdue: false, soon: false };
    }
    if (diffDays < 0) return { text: relativeTime(dueAt) + ' (overdue)', overdue: true, soon: false };
    if (diffDays <= 7) return { text: relativeTime(dueAt), overdue: false, soon: true };
    return { text: relativeTime(dueAt), overdue: false, soon: false };
  }

  function priorityClass(p) {
    return { critical: 'priority-critical', high: 'priority-high', medium: 'priority-medium', low: 'priority-low' }[p] || 'priority-medium';
  }

  function statusClass(s) {
    return { done: 'status-done', in_progress: 'status-in_progress', pending: 'status-pending', cancelled: 'status-cancelled' }[s] || 'status-pending';
  }

  function categoryClass(c) {
    return c ? `cat-${c}` : 'cat-fact';
  }

  return { relativeTime, dueLabel, priorityClass, statusClass, categoryClass };
})();