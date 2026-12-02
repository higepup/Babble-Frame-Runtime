// OSC page: the route editor (generated from route_schema()), layout previews, per-route status, the monitor of
// sent and received addresses, the message log and a test sender.
'use strict';

(() => {
    const P = B.pages.osc = {};
    let routes = [], schema = [], layouts = [], status = new Map(), dirty = false;
    const open = new Set();
    let monTab = 'sent', mon = null;

    P.init = () => {
        B.$('routes-add').onclick = () => {
            let n = 1;
            while (routes.some((r) => r.id === 'route' + n)) n++;
            const base = routes[0] ? JSON.parse(JSON.stringify(routes[0])) : {};
            const lay = layouts[0] || {};
            routes.push(Object.assign(base, {
                id: 'route' + n, label: 'Route ' + n, enabled: true, host: base.host || '127.0.0.1',
                port: lay.default_port || 9000, group: 'all', layout: lay.id || 'custom', custom: [], prefix: '',
            }));
            open.add('route' + n);
            setDirty(true);
            renderRoutes();
        };
        B.$('routes-apply').onclick = applyRoutes;
        B.$('routes-revert').onclick = () => loadRoutes(true);

        B.$('mon-tabs').addEventListener('click', (e) => {
            const t = e.target.closest('button');
            if (!t) return;
            monTab = t.dataset.t;
            for (const b of B.$('mon-tabs').children) b.classList.toggle('on', b === t);
            renderMonitor();
        });
        B.$('mon-filter').addEventListener('input', renderMonitor);
        B.$('mon-clear').onclick = () => monAction({ action: 'clear' });
        B.$('mon-listen').onclick = () => monAction({ action: 'listen', port: +B.$('mon-port').value });
        B.$('test-send').onclick = testSend;
        B.$('test-type').addEventListener('change', () => {
            const t = B.$('test-type').value;
            B.$('test-value').step = t === 'float' ? 0.1 : 1;
        });

        B.poll('osc', refreshStatus, 1000);
        B.poll('osc', refreshMonitor, 500);
    };

    P.show = async () => {
        B.$('osc-routes-panel').classList.toggle('hidden', !B.info.features.router);
        B.$('osc-monitor-panel').classList.toggle('hidden', !B.info.features.monitor);
        try {
            const l = await B.get('api/osc/layouts');
            layouts = l.layouts || [];
        } catch (e) { layouts = []; }
        if (B.info.features.router && !dirty) await loadRoutes(false);
        refreshMonitor();
    };

    function setDirty(d) {
        dirty = d;
        B.$('routes-dirty').classList.toggle('hidden', !d);
    }

    async function loadRoutes(notify) {
        try {
            const r = await B.get('api/osc/routes');
            routes = r.routes || [];
            schema = r.schema || [];
            status = new Map((r.status || []).map((s) => [s.id, s]));
            setDirty(false);
            renderRoutes();
            if (notify) B.toast('Reverted to the running routes');
        } catch (e) { B.fail(e); }
    }

    async function applyRoutes() {
        try {
            await B.api('PUT', 'api/osc/routes', routes);
            B.toast('Routes applied');
            await loadRoutes(false);
        } catch (e) { B.fail(e); }
    }

    async function refreshStatus() {
        if (!B.info.features.router) return;
        const r = await B.get('api/osc/routes');
        status = new Map((r.status || []).map((s) => [s.id, s]));
        if (!dirty && JSON.stringify(r.routes) !== JSON.stringify(routes)) {
            routes = r.routes;
            schema = r.schema || schema;
            renderRoutes();
        } else {
            for (const rt of routes) updateHead(rt);
        }
    }

    const layoutOf = (id) => layouts.find((l) => l.id === id);

    function renderRoutes() {
        const box = B.$('routes');
        box.textContent = '';
        if (!routes.length) box.append(B.el('div', { class: 'empty' }, 'No routes. Add one to send OSC.'));
        routes.forEach((rt, i) => {
            const card = B.el('div', { class: 'route' + (open.has(rt.id) ? '' : ' collapsed') });
            card.dataset.id = rt.id;
            const en = B.el('input', { type: 'checkbox', checked: rt.enabled !== false });
            en.addEventListener('click', (e) => e.stopPropagation());
            en.addEventListener('change', () => { rt.enabled = en.checked; setDirty(true); if (rt._form) rt._form.set(stripUi(rt)); });
            const head = B.el('div', { class: 'head', onclick: () => { card.classList.toggle('collapsed'); if (card.classList.contains('collapsed')) open.delete(rt.id); else open.add(rt.id); } },
                B.el('label', { class: 'switch', title: 'Enabled', onclick: (e) => e.stopPropagation() }, en, B.el('span')),
                B.el('span', { class: 'title' }), B.el('span', { class: 'muted mono rid' }), B.el('span', { class: 'spacer' }),
                B.el('span', { class: 'stat' }));
            card.append(head);

            const body = B.el('div', { class: 'body' });
            const hasId = schema.some((f) => f.key === 'id');
            if (!hasId) {
                const idIn = B.el('input', { value: rt.id, spellcheck: false, pattern: '[a-z0-9_-]+' });
                idIn.addEventListener('change', () => {
                    open.delete(rt.id);
                    rt.id = idIn.value.trim();
                    card.dataset.id = rt.id;
                    open.add(rt.id);
                    setDirty(true);
                    updateHead(rt);
                });
                body.append(B.el('div', { class: 'field', style: { marginTop: '6px' } }, B.el('div', { class: 'lbl' }, 'Id'), B.el('div', { class: 'ctl' }, idIn)));
            }
            const preview = B.el('div');
            const form = B.buildForm(schema, stripUi(rt), {
                onChange: (v, key) => {
                    const keepForm = rt._form;
                    for (const k of Object.keys(rt)) if (!k.startsWith('_')) delete rt[k];
                    Object.assign(rt, JSON.parse(JSON.stringify(v)), { _form: keepForm });
                    en.checked = rt.enabled !== false;
                    setDirty(true);
                    updateHead(rt);
                    if (['layout', 'group', 'prefix', 'custom'].includes(key)) renderPreview(rt, preview);
                },
            });
            rt._form = form;
            Object.defineProperty(rt, '_form', { enumerable: false, writable: true, value: form });
            body.append(form.el, preview,
                B.el('div', { class: 'row', style: { marginTop: '8px' } },
                    B.el('button', { onclick: () => toCustom(rt) , title: 'Copy the layout mappings into the custom list and switch to the custom layout, to edit them' }, 'Edit layout as custom'),
                    B.el('button', { onclick: () => duplicate(i) }, 'Duplicate'),
                    B.el('button', { class: 'danger', onclick: () => { if (confirm(`Delete route "${rt.label || rt.id}"?`)) { routes.splice(i, 1); setDirty(true); renderRoutes(); } } }, 'Delete')));
            card.append(body);
            box.append(card);
            updateHead(rt);
            renderPreview(rt, preview);
        });
    }

    // The route without the UI-only fields.
    function stripUi(rt) {
        const o = {};
        for (const [k, v] of Object.entries(rt)) if (!k.startsWith('_')) o[k] = v;
        return o;
    }

    function updateHead(rt) {
        const card = [...B.$('routes').children].find((c) => c.dataset && c.dataset.id === rt.id);
        if (!card) return;
        card.dataset.id = rt.id;
        card.querySelector('.title').textContent = rt.label || rt.id;
        card.querySelector('.rid').textContent = `${rt.id} · ${rt.group} · ${(layoutOf(rt.layout) || {}).label || rt.layout}`;
        const st = status.get(rt.id), s = card.querySelector('.stat');
        s.textContent = '';
        s.append(B.el('span', { class: 'badge' }, `→ ${rt.host}:${rt.port}`), ' ');
        if (!st) { s.append(B.el('span', { class: 'badge' }, dirty ? 'not applied' : 'no status')); return; }
        if (rt.enabled === false) s.append(B.el('span', { class: 'badge' }, 'disabled'));
        else s.append(B.el('span', { class: 'badge ' + (st.active ? 'ok' : 'bad') }, st.active ? `${st.msgs_per_s} msg/s` : 'inactive'));
        s.append(' ', B.el('span', { class: 'badge', title: 'Messages sent' }, `${st.sent} sent`));
        if (st.errors) s.append(' ', B.el('span', { class: 'badge bad', title: st.error }, `${st.errors} errors`));
        if (st.unresolved && st.unresolved.length)
            s.append(' ', B.el('span', { class: 'badge warn', title: 'Expressions that read missing signals:\n' + st.unresolved.join('\n') }, `${st.unresolved.length} unresolved`));
        if (st.error && !st.errors) s.append(' ', B.el('span', { class: 'badge bad' }, st.error));
    }

    // The table of address <- expression for the route's layout and group, plus its custom mappings.
    function renderPreview(rt, box) {
        box.textContent = '';
        const lay = layoutOf(rt.layout);
        const maps = [];
        if (lay) for (const m of (lay.mappings[rt.group] || [])) maps.push(Object.assign({ from: lay.label }, m));
        for (const m of rt.custom || []) maps.push(Object.assign({ from: rt.layout === 'custom' ? 'custom' : 'extra' }, m));
        const prefix = rt.prefix || (lay ? lay.default_prefix : '');
        box.append(B.el('h3', {}, `Addresses (${maps.length})`, lay ? ` · ${lay.description}` : ''));
        if (!maps.length) { box.append(B.el('div', { class: 'muted' }, 'This route sends nothing.')); return; }
        const tb = B.el('tbody');
        for (const m of maps) {
            const known = B.S.idx.has(m.expr);
            const val = B.el('td', { class: 'num mono' });
            val.dataset.expr = m.expr;
            tb.append(B.el('tr', {}, B.el('td', { class: 'mono' }, m.address.replace('{prefix}', prefix)),
                B.el('td', { class: 'mono' }, '← ', B.el('span', { style: { color: known || /\(/.test(m.expr) || !isNaN(+m.expr) ? '' : 'var(--warn)' }, title: known ? '' : 'not a live signal' }, m.expr)),
                B.el('td', { class: 'muted' }, m.type || 'float', m.scale !== undefined && m.scale !== 1 ? ` ×${m.scale}` : '', m.offset ? ` +${m.offset}` : ''),
                val, B.el('td', { class: 'muted' }, m.from)));
        }
        box.append(B.el('div', { class: 'tablewrap', style: { maxHeight: '260px' } },
            B.el('table', { class: 'preview' }, B.el('thead', {}, B.el('tr', {}, ['Address', 'Expression', 'Type', 'Value', 'From'].map((h) => B.el('th', {}, h)))), tb)));
    }

    function toCustom(rt) {
        const lay = layoutOf(rt.layout);
        if (!lay) { B.toast('The route already uses the custom layout'); return; }
        const prefix = rt.prefix || lay.default_prefix;
        rt.custom = (lay.mappings[rt.group] || []).map((m) => Object.assign({}, m, { address: m.address.replace('{prefix}', prefix) })).concat(rt.custom || []);
        rt.layout = 'custom';
        open.add(rt.id);
        setDirty(true);
        renderRoutes();
    }

    function duplicate(i) {
        const c = JSON.parse(JSON.stringify(stripUi(routes[i])));
        let n = 2;
        while (routes.some((r) => r.id === `${c.id}_${n}`)) n++;
        c.id = `${c.id}_${n}`;
        c.label = (c.label || c.id) + ' copy';
        routes.splice(i + 1, 0, c);
        open.add(c.id);
        setDirty(true);
        renderRoutes();
    }

    // Monitor.
    async function refreshMonitor() {
        if (!B.info.features.monitor || B.$('mon-pause').checked) return;
        try { mon = await B.get('api/osc/monitor?recent=200'); } catch (e) { return; }
        renderMonitor();
    }

    async function monAction(body) {
        try {
            await B.api('POST', 'api/osc/monitor', body);
            if (body.action === 'listen') B.toast('Listening on UDP ' + body.port);
            refreshMonitor();
        } catch (e) { B.fail(e); }
    }

    function renderMonitor() {
        if (!mon) return;
        const ports = B.$('mon-ports');
        ports.textContent = '';
        for (const p of mon.listening || [])
            ports.append(B.el('span', { class: 'chip' }, 'udp ' + p, B.el('button', { title: 'Stop listening', onclick: () => monAction({ action: 'unlisten', port: p }) }, '×')));
        const q = B.$('mon-filter').value.toLowerCase();
        const match = (e) => !q || [e.address, e.sender, e.dest, e.source].some((s) => (s || '').toLowerCase().includes(q));
        const recvAddrs = new Set((mon.received || []).map((e) => e.address));
        const sentAddrs = new Set((mon.sent || []).map((e) => e.address));
        const known = new Set([...sentAddrs, ...recvAddrs]);
        const dl = B.$('test-addrs');
        if (dl.childElementCount !== known.size) { dl.textContent = ''; for (const a of known) dl.append(B.el('option', { value: a })); }

        const wrap = B.$('mon-table');
        const scroll = wrap.scrollTop;
        wrap.textContent = '';
        const valCell = (v) => B.el('td', { class: 'num mono' }, B.el('span', { class: 'valbar' }, B.el('i', { style: { width: B.clamp(Math.abs(v), 0, 1) * 100 + '%' } })), B.fmt(v));
        const age = (ms) => (ms < 1000 ? ms + ' ms' : (ms / 1000).toFixed(1) + ' s');
        let table;
        if (monTab === 'sent' || monTab === 'received') {
            const sent = monTab === 'sent';
            const list = (sent ? mon.sent : mon.received || []).filter(match)
                .sort((a, b) => (a.sender + a.address).localeCompare(b.sender + b.address));
            const tb = B.el('tbody');
            for (const e of list) {
                const echo = sent ? recvAddrs.has(e.address) : sentAddrs.has(e.address);
                const tr = B.el('tr', { class: (echo ? 'echo ' : '') + (e.age_ms > 3000 ? 'stale' : ''), title: echo ? (sent ? 'Also received' : 'Also sent by this runtime') : '' },
                    B.el('td', { class: 'mono' }, e.sender), B.el('td', { class: 'mono' }, e.dest), B.el('td', { class: 'mono' }, e.address),
                    sent ? B.el('td', { class: 'mono muted' }, e.source) : null,
                    valCell(e.last), B.el('td', { class: 'num' }, e.rate_hz.toFixed(1)), B.el('td', { class: 'num' }, e.count), B.el('td', { class: 'num' }, age(e.age_ms)));
                tr.style.cursor = 'pointer';
                tr.title += (tr.title ? '\n' : '') + 'Click to put this address into the test sender';
                tr.addEventListener('click', () => {
                    B.$('test-addr').value = e.address;
                    if (sent) { const [h, p] = e.dest.split(':'); if (h) B.$('test-host').value = h; if (p) B.$('test-port').value = p; }
                });
                tb.append(tr);
            }
            const cols = sent ? ['Sender', 'Destination', 'Address', 'Source', 'Last value', 'Rate (Hz)', 'Count', 'Age']
                : ['From', 'Port', 'Address', 'Last value', 'Rate (Hz)', 'Count', 'Age'];
            table = B.el('table', {}, B.el('thead', {}, B.el('tr', {}, cols.map((h) => B.el('th', { class: /Rate|Count|Age|value/.test(h) ? 'num' : '' }, h)))), tb);
            if (!list.length) tb.append(B.el('tr', {}, B.el('td', { colspan: cols.length, class: 'muted' },
                sent ? 'Nothing sent yet.' : (mon.listening || []).length ? 'Nothing received yet.' : 'Not listening on any port. Add one above (e.g. 9001).')));
        } else {
            const tb = B.el('tbody');
            for (const m of (mon.recent || []).filter((m) => match(m)).slice().reverse())
                tb.append(B.el('tr', {}, B.el('td', { class: 'num muted' }, '-' + age(m.ago_ms)), B.el('td', {}, m.incoming ? B.el('span', { class: 'badge ok' }, 'in') : B.el('span', { class: 'badge' }, 'out')),
                    B.el('td', { class: 'mono' }, m.sender), B.el('td', { class: 'mono' }, m.dest), B.el('td', { class: 'mono' }, m.address), B.el('td', { class: 'mono num' }, m.value)));
            table = B.el('table', {}, B.el('thead', {}, B.el('tr', {}, ['Time', 'Dir', 'From', 'To', 'Address', 'Value'].map((h) => B.el('th', {}, h)))), tb);
        }
        wrap.append(table);
        wrap.scrollTop = scroll;
        B.$('mon-note').classList.toggle('hidden', monTab === 'log');
    }

    async function testSend() {
        const type = B.$('test-type').value;
        const raw = +B.$('test-value').value;
        const body = { host: B.$('test-host').value.trim(), port: +B.$('test-port').value, address: B.$('test-addr').value.trim(), type, value: type === 'bool' ? raw >= 0.5 : raw };
        try {
            const r = await B.api('POST', 'api/osc/test', body);
            B.$('test-result').textContent = `sent ${r.bytes} bytes to ${r.dest}`;
            refreshMonitor();
        } catch (e) { B.$('test-result').textContent = ''; B.fail(e); }
    }

    P.frame = () => {
        // Live values in the layout previews.
        for (const td of document.querySelectorAll('#routes .route:not(.collapsed) td[data-expr]')) {
            const v = B.value(td.dataset.expr);
            td.textContent = v ? B.fmt(v.mapped) : '';
        }
    };
})();
