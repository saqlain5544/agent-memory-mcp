// ── api.js ──────────────────────────────────────────────────────────────
// Thin fetch wrapper. All callers go through `api.get/post/etc` so we
// have a single place to add auth, retries, error telemetry, etc.

const Api = (() => {
  const base = '';

  async function request(method, path, { body, query } = {}) {
    let url = base + path;
    if (query) {
      const qs = Object.entries(query)
        .filter(([_, v]) => v !== undefined && v !== null && v !== '')
        .map(([k, v]) => encodeURIComponent(k) + '=' + encodeURIComponent(v))
        .join('&');
      if (qs) url += (url.includes('?') ? '&' : '?') + qs;
    }
    const opts = {
      method,
      headers: { 'Accept': 'application/json' },
    };
    if (body !== undefined) {
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(body);
    }
    const start = performance.now();
    const res = await fetch(url, opts);
    const ms = Math.round(performance.now() - start);
    const ct = res.headers.get('content-type') || '';
    let data;
    if (ct.includes('application/json')) {
      data = await res.json();
    } else {
      data = await res.text();
    }
    if (!res.ok) {
      const err = new Error(`HTTP ${res.status}: ${path}`);
      err.status = res.status;
      err.detail = (data && data.detail) || data;
      err.latency_ms = ms;
      throw err;
    }
    if (data && typeof data === 'object') data.latency_ms = ms;
    return data;
  }

  return {
    get:   (path, opts)  => request('GET',    path, opts),
    post:  (path, body, opts) => request('POST',   path, { ...opts, body }),
    put:   (path, body, opts) => request('PUT',    path, { ...opts, body }),
    patch: (path, body, opts) => request('PATCH',  path, { ...opts, body }),
    del:   (path, opts)  => request('DELETE', path, opts),
  };
})();