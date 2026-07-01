// ── components.js ───────────────────────────────────────────────────────
// Reusable rendering primitives. Each takes data and returns an HTMLElement.

const Components = (() => {
  // ── Helpers ───────────────────────────────────────────────────────────
  function esc(s) {
    const d = document.createElement('div');
    d.textContent = String(s ?? '');
    return d.innerHTML;
  }

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === 'class') node.className = v;
      else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
      else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
      else if (k === 'html') node.innerHTML = v;
      else if (v === true) node.setAttribute(k, '');
      else node.setAttribute(k, v);
    }
    for (const c of children.flat()) {
      if (c == null || c === false) continue;
      if (typeof c === 'string' || typeof c === 'number') {
        node.appendChild(document.createTextNode(String(c)));
      } else {
        node.appendChild(c);
      }
    }
    return node;
  }

  // ── Card ──────────────────────────────────────────────────────────────
  function card({ label, value, sub, alert }) {
    return el('div', { class: 'card ' + (alert ? `alert-${alert}` : '') },
      el('div', { class: 'card-title' }, label),
      el('div', { class: 'card-value' }, value),
      sub ? el('div', { class: 'card-sub' }, sub) : null,
    );
  }

  // ── Stats grid ────────────────────────────────────────────────────────
  function statsGrid(items) {
    return el('div', { class: 'stats-grid' }, ...items.map(card));
  }

  // ── Badge ─────────────────────────────────────────────────────────────
  function badge(text, kind) {
    return el('span', { class: 'badge ' + (kind || '') }, String(text));
  }

  // ── Sparkline ─────────────────────────────────────────────────────────
  function sparkline(values, { width = 200, height = 36 } = {}) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('width', width);
    svg.setAttribute('height', height);
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.classList.add('sparkline');

    if (!values || values.length === 0) {
      return svg;
    }
    const max = Math.max(...values, 1);
    const stepX = width / Math.max(values.length - 1, 1);
    const padY = 4;
    const innerH = height - padY * 2;

    // Area fill (gradient)
    const defs = document.createElementNS(ns, 'defs');
    const grad = document.createElementNS(ns, 'linearGradient');
    grad.setAttribute('id', 'sparkgrad');
    grad.setAttribute('x1', '0'); grad.setAttribute('x2', '0');
    grad.setAttribute('y1', '0'); grad.setAttribute('y2', '1');
    grad.innerHTML = `<stop offset="0%" stop-color="var(--accent)" stop-opacity="0.4"/>
                      <stop offset="100%" stop-color="var(--accent)" stop-opacity="0"/>`;
    defs.appendChild(grad);
    svg.appendChild(defs);

    // Line path
    const linePath = values.map((v, i) => {
      const x = i * stepX;
      const y = padY + innerH - (v / max) * innerH;
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    const line = document.createElementNS(ns, 'path');
    line.setAttribute('d', linePath);
    line.setAttribute('fill', 'none');
    line.setAttribute('stroke', 'var(--accent)');
    line.setAttribute('stroke-width', '1.5');
    line.setAttribute('stroke-linejoin', 'round');
    line.setAttribute('stroke-linecap', 'round');
    svg.appendChild(line);

    // Area path
    const areaPath = linePath
      + ` L${(values.length - 1) * stepX},${height} L0,${height} Z`;
    const area = document.createElementNS(ns, 'path');
    area.setAttribute('d', areaPath);
    area.setAttribute('fill', 'url(#sparkgrad)');
    svg.appendChild(area);

    return svg;
  }

  // ── Bar chart (horizontal) ────────────────────────────────────────────
  function barRow({ label, count, total, color = 'var(--accent)' }) {
    const pct = total > 0 ? (count / total) * 100 : 0;
    return el('div', { class: 'bar-row' },
      el('span', { class: 'label' }, label),
      el('span', { class: 'count' }, String(count)),
      el('div', { class: 'track' },
        el('div', { class: 'fill', style: { width: pct.toFixed(1) + '%', background: color } }),
      ),
    );
  }

  // ── Donut / pie ───────────────────────────────────────────────────────
  function donut(segments, { size = 160 } = {}) {
    const ns = 'http://www.w3.org/2000/svg';
    const r = size / 2 - 8;
    const cx = size / 2, cy = size / 2;
    const total = segments.reduce((s, x) => s + x.value, 0);

    const wrap = el('div', { class: 'pie', style: { width: size + 'px', height: size + 'px' } });
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('width', size);
    svg.setAttribute('height', size);
    svg.setAttribute('viewBox', `0 0 ${size} ${size}`);
    wrap.appendChild(svg);

    if (total === 0) {
      const circle = document.createElementNS(ns, 'circle');
      circle.setAttribute('cx', cx);
      circle.setAttribute('cy', cy);
      circle.setAttribute('r', r);
      circle.setAttribute('fill', 'none');
      circle.setAttribute('stroke', 'var(--surface-3)');
      circle.setAttribute('stroke-width', '16');
      svg.appendChild(circle);
    } else {
      let acc = 0;
      for (const seg of segments) {
        const startAngle = (acc / total) * Math.PI * 2 - Math.PI / 2;
        const endAngle = ((acc + seg.value) / total) * Math.PI * 2 - Math.PI / 2;
        acc += seg.value;

        const x1 = cx + r * Math.cos(startAngle);
        const y1 = cy + r * Math.sin(startAngle);
        const x2 = cx + r * Math.cos(endAngle);
        const y2 = cy + r * Math.sin(endAngle);
        const largeArc = endAngle - startAngle > Math.PI ? 1 : 0;

        const d = `M ${cx} ${cy} L ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2} Z`;
        const path = document.createElementNS(ns, 'path');
        path.setAttribute('d', d);
        path.setAttribute('fill', seg.color || 'var(--accent)');
        path.setAttribute('stroke', 'var(--surface-1)');
        path.setAttribute('stroke-width', '2');
        svg.appendChild(path);
      }
      // Inner cutout
      const inner = document.createElementNS(ns, 'circle');
      inner.setAttribute('cx', cx);
      inner.setAttribute('cy', cy);
      inner.setAttribute('r', r * 0.55);
      inner.setAttribute('fill', 'var(--surface-1)');
      svg.appendChild(inner);
    }

    wrap.appendChild(el('div', { class: 'pie-center' },
      el('div', { class: 'num' }, String(total)),
      el('div', { class: 'lbl' }, 'total'),
    ));
    return wrap;
  }

  // ── Empty state ───────────────────────────────────────────────────────
  function emptyState({ icon = '∅', title, desc }) {
    return el('div', { class: 'state' },
      el('div', { class: 'state-icon' }, icon),
      el('div', { class: 'state-title' }, title || 'Nothing here yet'),
      desc ? el('div', { class: 'state-desc' }, desc) : null,
    );
  }

  // ── Loading skeleton ──────────────────────────────────────────────────
  function skeleton({ width = '100%', height = '14px' } = {}) {
    return el('div', { class: 'skeleton', style: { width, height } });
  }

  // ── Banner ────────────────────────────────────────────────────────────
  function banner({ kind = 'info', title, items }) {
    const wrap = el('div', { class: 'banner ' + kind });
    if (title) wrap.appendChild(el('div', { class: 'banner-title' }, title));
    if (items) {
      for (const it of items) {
        wrap.appendChild(el('div', { class: 'banner-row' }, ...it));
      }
    }
    return wrap;
  }

  // ── Modal ─────────────────────────────────────────────────────────────
  function modal({ title, body, onClose }) {
    const host = el('div', { class: 'modal-host' });
    const close = () => {
      host.remove();
      if (onClose) onClose();
    };
    const m = el('div', { class: 'modal' },
      el('div', { class: 'modal-header' },
        el('div', { class: 'modal-title' }, title),
        el('button', { class: 'modal-close', onclick: close, 'aria-label': 'Close' }, '×'),
      ),
      el('div', { class: 'modal-body' }, body),
    );
    host.appendChild(m);
    host.addEventListener('click', (e) => { if (e.target === host) close(); });
    document.body.appendChild(host);
    // Force reflow then add .open for animation
    requestAnimationFrame(() => host.classList.add('open'));
    return { host, close };
  }

  return { el, esc, card, statsGrid, badge, sparkline, barRow, donut, emptyState, skeleton, banner, modal };
})();