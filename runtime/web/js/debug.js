// Debug page: a multi-signal time graph, live settings, stats, runtime info and the log.
'use strict';

(() => {
    const P = B.pages.debug = {};
    let graph, picked = ['jawOpen', 'LeftEyeLid', 'LeftEyeX'], logLines = [];
    try { const s = JSON.parse(localStorage.getItem('babble.debugSignals')); if (Array.isArray(s)) picked = s; } catch (e) { /* Defaults. */ }

    P.init = () => {
        graph = new B.Plot(B.$('dbg-graph'), { l: 36, b: 20 });
        B.signalPicker(B.$('dbg-add'), (n) => {
            B.$('dbg-add').value = '';
            if (n && !picked.includes(n)) { picked.push(n); savePicked(); renderChips(); }
        });
        renderChips();
        B.$('dbg-settings-reload').onclick = loadSettings;
        B.$('dbg-log-filter').addEventListener('input', renderLogs);
        B.poll('debug', loadStats, 2000);
        B.poll('debug', loadLogs, 2000);
    };

    P.show = () => {
        B.$('dbg-settings-panel').classList.toggle('hidden', !B.info.features.settings);
        B.$('dbg-logs-panel').classList.toggle('hidden', !B.info.features.logs);
        B.$('dbg-info').textContent = JSON.stringify(B.info, null, 2);
        loadSettings();
        loadStats(true);
        loadLogs();
    };

    function savePicked() { try { localStorage.setItem('babble.debugSignals', JSON.stringify(picked)); } catch (e) { /* No storage. */ } }

    function renderChips() {
        const box = B.$('dbg-chips');
        box.textContent = '';
        picked.forEach((n, i) => box.append(B.el('span', { class: 'chip' },
            B.el('i', { style: { background: B.palette[i % B.palette.length] } }), n,
            B.el('button', { title: 'Remove', onclick: () => { picked.splice(i, 1); savePicked(); renderChips(); } }, '×'))));
    }

    P.frame = () => {
        if (B.$('dbg-pause').checked) return;
        const secs = +B.$('dbg-window').value, now = performance.now();
        const showRaw = B.$('dbg-raw').checked, showMapped = B.$('dbg-mapped').checked;
        const series = [];
        let lo = 0, hi = 1;
        picked.forEach((n, i) => {
            const col = B.palette[i % B.palette.length];
            if (showRaw) series.push([B.series(n, 'raw', secs, now), col, [4, 3], 1.2]);
            if (showMapped) series.push([B.series(n, 'mapped', secs, now), col, null, 2]);
            if (B.isSigned(n)) lo = -1;
        });
        for (const [s] of series) for (const v of s.v) if (!isNaN(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
        if (!graph.begin(-secs, 0, lo, hi)) return;
        const xt = [];
        for (let x = -secs; x <= 0; x += secs / 5) xt.push(x);
        graph.grid(xt, [lo, (lo + hi) / 2, hi].filter((x, i, a) => a.indexOf(x) === i), (x) => x.toFixed(0) + 's', (y) => +y.toFixed(2));
        for (const [s, col, dash, w] of series) graph.line(s.t, s.v, col, w, dash);
    };

    async function loadSettings() {
        if (!B.info.features.settings) return;
        const box = B.$('dbg-settings');
        let list;
        try { list = (await B.get('api/settings')).settings || []; } catch (e) { box.textContent = e.message; return; }
        box.textContent = '';
        if (!list.length) box.append(B.el('div', { class: 'empty' }, 'No live settings.'));
        for (const s of list) {
            const apply = async (value) => {
                try {
                    await B.api('POST', 'api/settings', { id: s.id, value });
                    B.toast(`${s.label || s.id} = ${JSON.stringify(value)}`);
                } catch (e) { B.fail(e); }
                loadSettings();
            };
            let ctl;
            if (Array.isArray(s.options) && s.options.length) {
                ctl = B.el('select');
                s.options.forEach((o, i) => ctl.append(B.el('option', { value: JSON.stringify(o), selected: JSON.stringify(o) === JSON.stringify(s.value) },
                    (s.labels && s.labels[i]) || String(o))));
                if (!s.options.some((o) => JSON.stringify(o) === JSON.stringify(s.value)))
                    ctl.prepend(B.el('option', { value: JSON.stringify(s.value), selected: true }, String(s.value)));
                ctl.addEventListener('change', () => apply(JSON.parse(ctl.value)));
            } else if (typeof s.value === 'boolean') {
                const cb = B.el('input', { type: 'checkbox', checked: s.value });
                cb.addEventListener('change', () => apply(cb.checked));
                ctl = B.el('label', { class: 'switch' }, cb, B.el('span'));
            } else if (typeof s.value === 'number') {
                ctl = B.el('input', { type: 'number', value: s.value, step: 'any' });
                ctl.addEventListener('change', () => apply(+ctl.value));
            } else {
                ctl = B.el('input', { type: 'text', value: s.value ?? '' });
                ctl.addEventListener('change', () => apply(ctl.value));
            }
            box.append(B.el('div', { class: 'field', title: s.id },
                B.el('div', { class: 'lbl' }, s.label || s.id), B.el('div', { class: 'ctl' }, ctl),
                B.el('div', { class: 'hint' }, (s.hint ? s.hint + ' · ' : '') + s.id)));
        }
    }

    async function loadStats(force) {
        if (!B.info.features.stats) { B.$('dbg-stats').textContent = 'Stats are not available.'; return; }
        if (!force && !B.$('dbg-stats-auto').checked) return;
        try {
            const t = await B.get('api/stats');
            // The registry renders one JSON line; show it indented when it parses.
            let text = t;
            try { text = JSON.stringify(JSON.parse(t), null, 2); } catch (e) { /* Plain text. */ }
            B.$('dbg-stats').textContent = text;
        } catch (e) { B.$('dbg-stats').textContent = e.message; }
    }

    async function loadLogs() {
        if (!B.info.features.logs) return;
        try { logLines = (await B.get('api/logs?n=400')).lines || []; } catch (e) { return; }
        renderLogs();
    }

    function renderLogs() {
        const pre = B.$('dbg-logs'), q = B.$('dbg-log-filter').value.toLowerCase();
        const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
        pre.textContent = '';
        for (const l of logLines) {
            if (q && !l.toLowerCase().includes(q)) continue;
            // Log lines look like "12:00:00.123 [  12.345678] W module    thread    message".
            const cls = /\] E /.test(l) ? 'log-err' : /\] W /.test(l) ? 'log-warn' : '';
            pre.append(B.el('div', { class: cls }, l));
        }
        if (B.$('dbg-log-auto').checked && (atEnd || !q)) pre.scrollTop = pre.scrollHeight;
    }
})();
