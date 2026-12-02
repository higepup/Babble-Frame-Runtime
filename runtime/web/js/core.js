// Shared helpers: API calls, the live value stream with history, DOM helpers and a tiny canvas plotter.
'use strict';

const B = window.B = {};

// The token comes from ?token= once and is kept for this browser tab.
B.token = (() => {
    const q = new URLSearchParams(location.search).get('token');
    try {
        if (q) sessionStorage.setItem('babble.token', q);
        return q || sessionStorage.getItem('babble.token') || '';
    } catch (e) {
        return q || '';
    }
})();

// Adds the token to an API URL (for EventSource and <img>, which cannot send headers).
B.url = (path) => {
    if (!B.token) return path;
    return path + (path.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(B.token);
};

// Calls the API and returns the parsed JSON (or text). Throws an Error with the server's message.
B.api = async (method, path, body) => {
    const opt = { method, headers: {} };
    if (B.token) opt.headers['X-Babble-Token'] = B.token;
    if (body !== undefined) {
        opt.headers['Content-Type'] = 'application/json';
        opt.body = JSON.stringify(body);
    }
    const res = await fetch(path, opt);
    const type = res.headers.get('Content-Type') || '';
    const data = type.includes('json') ? await res.json().catch(() => ({})) : await res.text();
    if (!res.ok) {
        const err = new Error((data && data.error) || res.status + ' ' + res.statusText);
        err.status = res.status;
        throw err;
    }
    return data;
};
B.get = (path) => B.api('GET', path);

B.$ = (id) => document.getElementById(id);

// Creates an element: B.el('div', {class: 'x', onclick: f}, 'text', child, ...).
B.el = (tag, attrs, ...children) => {
    const e = document.createElement(tag);
    if (attrs) {
        for (const [k, v] of Object.entries(attrs)) {
            if (v === undefined || v === null || v === false) continue;
            if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
            else if (k === 'class') e.className = v;
            else if (k === 'style' && typeof v === 'object') Object.assign(e.style, v);
            else if (k in e && typeof v !== 'string') e[k] = v;
            else e.setAttribute(k, v === true ? '' : v);
        }
    }
    for (const c of children.flat()) {
        if (c === undefined || c === null || c === false) continue;
        e.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return e;
};

B.toast = (msg, isError) => {
    const d = B.el('div', { class: isError ? 'err' : '' }, msg);
    B.$('toast').append(d);
    setTimeout(() => d.remove(), isError ? 6000 : 2500);
};
B.fail = (e) => B.toast(e.message || String(e), true);

B.fmt = (v, d = 3) => (v === undefined || v === null || isNaN(v)) ? '-' : Number(v).toFixed(d);
B.clamp = (v, a, b) => Math.min(b, Math.max(a, v));
B.debounce = (fn, ms) => {
    let t = 0;
    const f = (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
    f.flush = (...a) => { clearTimeout(t); fn(...a); };
    return f;
};
// Calls fn at most every ms, always with the latest arguments, and once more after the last call.
B.throttle = (fn, ms) => {
    let last = 0, timer = 0, args = null;
    return (...a) => {
        args = a;
        const now = performance.now();
        if (now - last >= ms) { last = now; fn(...args); return; }
        clearTimeout(timer);
        timer = setTimeout(() => { last = performance.now(); fn(...args); }, ms - (now - last));
    };
};

// Signal naming rules (the same as oscr::classify and remap::is_signed_signal).
B.isEye = (n) => n.includes('Eye') || n.startsWith('Pupil') || n.startsWith('Gaze');
B.isSigned = (n) => /Eye[XY]$/.test(n);
B.isInternal = (n) => n.startsWith('_');
B.mirror = (n) => {
    if (/Left/.test(n)) return n.replace(/Left/g, 'Right');
    if (/Right/.test(n)) return n.replace(/Right/g, 'Left');
    return null;
};

B.css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
B.palette = ['#4ea1ff', '#ffae42', '#3ecf8e', '#ff5d5d', '#b07cff', '#2ec4c4', '#f27ac2', '#c2c23a'];

// ---------------------------------------------------------------------------------------------------------------
// Live values and history.

B.S = {
    names: [], idx: new Map(), raw: [], mapped: [], hasMap: [], trace: [],
    seq: 0, calibrating: false, connected: false, lastMsg: 0, rate: 0,
};
B.info = { features: {} };

const HIST_CAP = 60 * 32;   // About 60 s at 30 Hz.
B.hist = { t: new Float64Array(HIST_CAP), n: 0, head: 0, raw: new Map(), mapped: new Map() };

function histPush(now) {
    const h = B.hist, S = B.S;
    h.t[h.head] = now;
    for (let i = 0; i < S.names.length; i++) {
        const n = S.names[i];
        let r = h.raw.get(n), m = h.mapped.get(n);
        if (!r) {
            r = new Float32Array(HIST_CAP).fill(NaN); m = new Float32Array(HIST_CAP).fill(NaN);
            h.raw.set(n, r); h.mapped.set(n, m);
        }
        r[h.head] = S.raw[i];
        m[h.head] = S.mapped[i];
    }
    h.head = (h.head + 1) % HIST_CAP;
    h.n = Math.min(h.n + 1, HIST_CAP);
}

// Returns {t: [...seconds ago, negative], v: [...]} of the last `seconds` for one signal.
B.series = (name, kind, seconds, now) => {
    const h = B.hist, buf = (kind === 'raw' ? h.raw : h.mapped).get(name);
    const t = [], v = [];
    if (!buf) return { t, v };
    for (let k = h.n; k >= 1; k--) {
        const i = (h.head - k + HIST_CAP) % HIST_CAP;
        const age = (h.t[i] - now) / 1000;
        if (age < -seconds) continue;
        t.push(age); v.push(buf[i]);
    }
    return { t, v };
};

B.value = (name) => {
    const i = B.S.idx.get(name);
    return i === undefined ? null : { raw: B.S.raw[i], mapped: B.S.mapped[i], hasMap: !!B.S.hasMap[i], trace: B.S.trace[i] };
};

B.listeners = { names: [], values: [] };
let es = null, rateCount = 0, rateT = performance.now();

function onData(d) {
    const S = B.S;
    if (d.names) {
        S.names = d.names;
        S.idx = new Map(d.names.map((n, i) => [n, i]));
        B.listeners.names.forEach((f) => f());
    }
    S.raw = d.raw || [];
    S.mapped = d.mapped || [];
    S.hasMap = d.has_map || [];
    S.trace = d.trace || [];
    S.seq = d.seq;
    if (S.calibrating !== !!d.calibrating) { S.calibrating = !!d.calibrating; }
    const now = performance.now();
    S.lastMsg = now;
    rateCount++;
    if (now - rateT > 1000) { S.rate = rateCount * 1000 / (now - rateT); rateCount = 0; rateT = now; }
    if (!B.paused) histPush(now);
    B.requestFrame();
}

B.startStream = () => {
    if (es) es.close();
    es = new EventSource(B.url('api/stream?hz=30'));
    es.onopen = () => { B.S.connected = true; B.updateConn(); };
    es.onerror = () => { B.S.connected = false; B.updateConn(); };
    es.onmessage = (ev) => {
        try { onData(JSON.parse(ev.data)); } catch (e) { console.warn('bad stream event', e); }
    };
};

B.updateConn = () => {
    const ok = B.S.connected && performance.now() - B.S.lastMsg < 2000;
    B.$('conn-dot').className = 'dot ' + (ok ? 'ok' : B.S.connected ? 'warn' : '');
    B.$('conn-text').textContent = ok ? `${B.S.rate.toFixed(0)} Hz` : B.S.connected ? 'no data' : 'offline';
};

// ---------------------------------------------------------------------------------------------------------------
// Pages and the frame loop. Each page registers {init, show, hide, frame}; only the active page renders.

B.pages = {};
B.active = 'live';
let frameQueued = false;
B.requestFrame = () => {
    if (frameQueued) return;
    frameQueued = true;
    requestAnimationFrame(() => {
        frameQueued = false;
        const p = B.pages[B.active];
        if (p && p.frame) {
            try { p.frame(); } catch (e) { console.error(e); }
        }
    });
};

// Runs fn every ms while `page` is the active page and the browser tab is visible.
B.poll = (page, fn, ms) => {
    let busy = false;
    const tick = async () => {
        if (B.active !== page || document.hidden || busy) return;
        busy = true;
        try { await fn(); } catch (e) { /* The page shows its own state. */ } finally { busy = false; }
    };
    setInterval(tick, ms);
    return tick;
};

// ---------------------------------------------------------------------------------------------------------------
// A small canvas plotter that handles the device pixel ratio and the theme colors.

class Plot {
    constructor(canvas, pad) {
        this.c = canvas;
        this.ctx = canvas.getContext('2d');
        this.h = +canvas.getAttribute('height') || 200;
        canvas.style.height = this.h + 'px';
        this.pad = Object.assign({ l: 36, r: 8, t: 8, b: 18 }, pad || {});
    }
    // Resizes to the CSS size, clears, and sets the data ranges. Returns false if the canvas is not visible.
    begin(x0, x1, y0, y1) {
        const dpr = window.devicePixelRatio || 1, w = this.c.clientWidth;
        if (!w) return false;
        if (this.c.width !== Math.round(w * dpr) || this.c.height !== Math.round(this.h * dpr)) {
            this.c.width = Math.round(w * dpr);
            this.c.height = Math.round(this.h * dpr);
        }
        this.w = w;
        const g = this.ctx;
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, w, this.h);
        Object.assign(this, { x0, x1, y0, y1 });
        this.col = Plot.colors();
        g.font = '10px system-ui, sans-serif';
        return true;
    }
    X(x) { return this.pad.l + (x - this.x0) / (this.x1 - this.x0 || 1) * (this.w - this.pad.l - this.pad.r); }
    Y(y) { return this.h - this.pad.b - (y - this.y0) / (this.y1 - this.y0 || 1) * (this.h - this.pad.t - this.pad.b); }
    grid(xticks, yticks, xfmt, yfmt) {
        const g = this.ctx, c = this.col;
        g.lineWidth = 1;
        g.strokeStyle = c.line;
        g.fillStyle = c.muted;
        g.textAlign = 'right';
        g.textBaseline = 'middle';
        for (const y of yticks) {
            const py = Math.round(this.Y(y)) + 0.5;
            g.beginPath(); g.moveTo(this.pad.l, py); g.lineTo(this.w - this.pad.r, py); g.stroke();
            g.fillText(yfmt ? yfmt(y) : y, this.pad.l - 4, py);
        }
        g.textAlign = 'center';
        g.textBaseline = 'top';
        for (const x of xticks) {
            const px = Math.round(this.X(x)) + 0.5;
            g.beginPath(); g.moveTo(px, this.pad.t); g.lineTo(px, this.h - this.pad.b); g.stroke();
            g.fillText(xfmt ? xfmt(x) : x, px, this.h - this.pad.b + 3);
        }
    }
    line(xs, ys, color, width, dash) {
        const g = this.ctx;
        g.save();
        g.beginPath();
        g.rect(this.pad.l, this.pad.t, this.w - this.pad.l - this.pad.r, this.h - this.pad.t - this.pad.b);
        g.clip();
        g.strokeStyle = color;
        g.lineWidth = width || 1.5;
        g.setLineDash(dash || []);
        g.beginPath();
        let pen = false;
        for (let i = 0; i < xs.length; i++) {
            const y = ys[i];
            if (y === null || isNaN(y)) { pen = false; continue; }
            const px = this.X(xs[i]), py = this.Y(y);
            if (pen) g.lineTo(px, py); else g.moveTo(px, py);
            pen = true;
        }
        g.stroke();
        g.restore();
    }
    dot(x, y, r, color, filled) {
        const g = this.ctx;
        g.beginPath();
        g.arc(this.X(x), this.Y(y), r, 0, Math.PI * 2);
        if (filled) { g.fillStyle = color; g.fill(); } else { g.strokeStyle = color; g.lineWidth = 2; g.stroke(); }
    }
    static colors() {
        if (!Plot._c) {
            Plot._c = {
                line: B.css('--line'), muted: B.css('--muted'), text: B.css('--text'), accent: B.css('--accent'),
                accent2: B.css('--accent2'), raw: B.css('--raw'), mapped: B.css('--mapped'), bg: B.css('--panel2'),
                good: B.css('--good'), bad: B.css('--bad'),
            };
        }
        return Plot._c;
    }
}
B.Plot = Plot;

// Builds a signal row with raw and mapped bars; update() sets the values.
B.sigRow = (name) => {
    const signed = B.isSigned(name);
    const ri = B.el('i'), mi = B.el('i'), vals = B.el('div', { class: 'vals' });
    const row = B.el('div', { class: 'sig' + (B.isInternal(name) ? ' internal' : ''), title: name },
        B.el('div', { class: 'name' }, name),
        B.el('div', { class: 'bars' },
            B.el('div', { class: 'bar r' + (signed ? ' signed' : '') }, ri),
            B.el('div', { class: 'bar m' + (signed ? ' signed' : '') }, mi)),
        vals);
    row.update = (raw, mapped, hasMap) => {
        B.setBar(ri, raw, signed);
        B.setBar(mi, mapped, signed);
        vals.textContent = B.fmt(raw, 2) + ' → ' + B.fmt(mapped, 2);
        vals.style.color = hasMap ? 'var(--accent2)' : '';
    };
    return row;
};

// Sets a bar fill element for a 0..1 value, or -1..1 (from the middle) for signed signals.
B.setBar = (i, v, signed) => {
    if (v === undefined || v === null || isNaN(v)) { i.style.width = '0'; return; }
    if (signed) {
        const c = B.clamp(v, -1, 1);
        i.style.left = (c < 0 ? 50 + c * 50 : 50) + '%';
        i.style.width = Math.abs(c) * 50 + '%';
    } else {
        i.style.left = '0';
        i.style.width = B.clamp(v, 0, 1) * 100 + '%';
    }
};

B.miniBar = (name) => {
    const signed = B.isSigned(name);
    const ri = B.el('i'), mi = B.el('i');
    const e = B.el('div', { class: 'minibar' },
        B.el('div', { class: 'bar r' + (signed ? ' signed' : '') }, ri),
        B.el('div', { class: 'bar m' + (signed ? ' signed' : '') }, mi));
    e.update = (r, m) => { B.setBar(ri, r, signed); B.setBar(mi, m, signed); };
    return e;
};

// A signal search popup under an input; onPick(name) is called on selection.
B.signalPicker = (input, onPick, extra) => {
    let pop = null;
    const close = () => { if (pop) { pop.remove(); pop = null; } };
    const open = () => {
        close();
        const q = input.value.toLowerCase();
        const names = (extra ? extra() : []).concat(B.S.names).filter((n, i, a) => a.indexOf(n) === i)
            .filter((n) => n.toLowerCase().includes(q)).slice(0, 80);
        if (!names.length) return;
        pop = B.el('div', { class: 'popup' });
        for (const n of names)
            pop.append(B.el('div', { onmousedown: (e) => { e.preventDefault(); close(); onPick(n); } }, n || '(none)'));
        const r = input.getBoundingClientRect();
        Object.assign(pop.style, { left: r.left + window.scrollX + 'px', top: r.bottom + window.scrollY + 2 + 'px' });
        document.body.append(pop);
    };
    input.addEventListener('focus', open);
    input.addEventListener('input', open);
    input.addEventListener('blur', () => setTimeout(close, 100));
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { close(); onPick(input.value.trim()); }
        if (e.key === 'Escape') close();
    });
};

// Saves a file to the user's computer.
B.download = (name, text) => {
    const a = B.el('a', { href: URL.createObjectURL(new Blob([text], { type: 'application/json' })), download: name });
    document.body.append(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
};
