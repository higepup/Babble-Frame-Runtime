// Remap page: the signal list, the schema-generated ParamMap editor with the transfer curve, the step trace and a
// time graph, profiles, calibration, import and export.
'use strict';

(() => {
    const P = B.pages.remap = {};
    const STEPS = ['source', 'normalized', 'deadzoned', 'curved', 'gained', 'output', 'smoothed', 'final'];
    const STEP_LABELS = ['src', 'norm', 'dead', 'curve', 'gain', 'out', 'smooth', 'final'];
    let profile = null, schema = [], sel = null, form = null, def = null;
    let curve = null, items = new Map(), plots = {}, editorName = null;
    let saved = true, calibTimer = 0;
    const defaults = new Map();
    let linkLR = false;
    try { linkLR = localStorage.getItem('babble.linkLR') === '1'; } catch (e) { /* No storage. */ }

    P.init = () => {
        B.$('remap-filter').addEventListener('input', renderList);
        B.$('remap-group').addEventListener('change', renderList);
        B.listeners.names.push(renderList);
        B.$('remap-bypass').addEventListener('change', async (e) => {
            try { await B.api('POST', 'api/remap/bypass', { on: e.target.checked }); profile.bypass = e.target.checked; markDirty(); }
            catch (err) { B.fail(err); e.target.checked = !e.target.checked; }
        });
        B.$('prof-load').onclick = () => profAction({ action: 'load', name: B.$('prof-select').value }, 'Loaded');
        B.$('prof-save').onclick = () => profAction({ action: 'save' }, 'Saved');
        B.$('prof-saveas').onclick = () => {
            const n = prompt('Save the active profile as:', profile ? profile.name + ' copy' : '');
            if (n) profAction({ action: 'save', name: n.trim() }, 'Saved as ' + n);
        };
        B.$('prof-dup').onclick = () => {
            const src = B.$('prof-select').value;
            const n = prompt(`Duplicate "${src}" as:`, src + ' copy');
            if (n) profAction({ action: 'duplicate', name: src, as: n.trim() }, 'Duplicated');
        };
        B.$('prof-new').onclick = () => {
            const n = prompt('Name of the new, empty profile:');
            if (n) profAction({ action: 'new', name: n.trim() }, 'Created ' + n);
        };
        B.$('prof-del').onclick = () => {
            const n = B.$('prof-select').value;
            if (n && confirm(`Delete the profile "${n}"? This cannot be undone.`)) profAction({ action: 'delete', name: n }, 'Deleted');
        };
        B.$('prof-export').onclick = async () => {
            try {
                const r = await B.get('api/remap');
                B.download((r.profile.name || 'profile') + '.json', JSON.stringify(r.profile, null, 2));
            } catch (e) { B.fail(e); }
        };
        B.$('prof-import').onclick = () => B.$('prof-file').click();
        B.$('prof-file').addEventListener('change', async (e) => {
            const f = e.target.files[0];
            e.target.value = '';
            if (!f) return;
            try {
                const j = JSON.parse(await f.text());
                if (!j || !Array.isArray(j.params)) throw new Error('not a profile: no "params" list');
                if (!confirm(`Import ${j.params.length} maps from ${f.name} into the active profile "${profile.name}"?`)) return;
                delete j.name;   // Keep the active profile's name.
                await B.api('PUT', 'api/remap', j);
                B.toast('Imported ' + f.name);
                await loadProfile();
                markDirty();
            } catch (err) { B.fail(err); }
        });
        B.$('calib-begin').onclick = calibBegin;
        B.$('calib-apply').onclick = () => calibEnd('end');
        B.$('calib-cancel').onclick = () => calibEnd('cancel');
        B.$('eyelink-reco').onclick = () => linkReco && setLink(linkReco, 'Using the recommended eye link');
        B.$('eyelink-off').onclick = () => linkDefault && setLink(linkDefault, 'Eyes are independent');
        B.$('ec-start').onclick = () => ecAct('eye_calibrate', 'Eye calibration started: follow the dot in the headset');
        B.$('ec-stop').onclick = () => ecAct('eye_stop', 'Eye calibration stopped');
        B.$('ec-off').onclick = () => ecAct('eye_off', 'Eye calibration off');
        // Fast while it runs (the dot), slow otherwise.
        B.poll('remap', () => (ec && ec.running) || Date.now() % 2000 < 260 ? ecLoad() : null, 200);
    };

    P.show = async () => {
        if (!B.info.features.remap) {
            B.$('page-remap').querySelector('.panel').classList.add('hidden');
            B.$('remap-editor').textContent = '';
            B.$('remap-editor').append(B.el('div', { class: 'empty' }, 'Remapping is not available in this runtime.'));
            return;
        }
        for (const id of ['prof-select', 'prof-load', 'prof-save', 'prof-saveas', 'prof-dup', 'prof-new', 'prof-del', 'prof-autosave'])
            B.$(id).closest('label, select, button').classList.toggle('hidden', !B.info.features.profiles);
        await loadProfile();
        loadProfiles();
        calibStatus();
        ecLoad();
    };

    P.select = (name) => {
        sel = name;
        renderList();
        if (profile) openEditor(name);
    };

    async function loadProfile() {
        try {
            const r = await B.get('api/remap');
            profile = r.profile;
            schema = r.schema || [];
            linkSchema = r.eye_link_schema || [];
            linkDefault = r.eye_link_default || null;
            linkReco = r.eye_link_recommended || null;
            B.$('eye-panel').classList.toggle('hidden', !linkSchema.length);
            B.$('remap-bypass').checked = !!profile.bypass;
            renderLink();
            renderList();
            if (sel) openEditor(sel, true);
        } catch (e) { B.fail(e); }
    }

    async function loadProfiles() {
        if (!B.info.features.profiles) return;
        try {
            const r = await B.get('api/remap/profiles');
            const s = B.$('prof-select');
            s.textContent = '';
            for (const n of r.profiles)
                s.append(B.el('option', { value: n, selected: n === r.current }, n + (n === r.active ? ' (active)' : '')));
            if (!r.profiles.includes(r.current))
                s.prepend(B.el('option', { value: r.current, selected: true }, r.current + ' (unsaved)'));
            setSaved(saved);
        } catch (e) { B.fail(e); }
    }

    async function profAction(body, msg) {
        try {
            await B.api('POST', 'api/remap/profiles', body);
            B.toast(msg);
            if (body.action !== 'duplicate' && body.action !== 'delete') setSaved(true);
            await loadProfile();
            await loadProfiles();
        } catch (e) { B.fail(e); }
    }

    function setSaved(s) {
        saved = s;
        const b = B.$('prof-state');
        b.textContent = s ? 'saved' : 'unsaved changes';
        b.className = 'badge ' + (s ? 'ok' : 'warn');
        if (!B.info.features.profiles) b.classList.add('hidden');
    }

    const autosave = B.debounce(async () => {
        if (!B.$('prof-autosave').checked || !B.info.features.profiles) return;
        try { await B.api('POST', 'api/remap/profiles', { action: 'save' }); setSaved(true); } catch (e) { B.fail(e); }
    }, 1500);
    function markDirty() { setSaved(false); autosave(); }

    const paramOf = (name) => profile && profile.params.find((p) => p.target === name);
    const isHidden = (name) => profile && (profile.hidden || []).includes(name);

    // The signal list: live signals plus virtual targets that only exist in the profile.
    function renderList() {
        const list = B.$('remap-list');
        if (!list) return;
        const q = B.$('remap-filter').value.toLowerCase(), grp = B.$('remap-group').value;
        const names = B.S.names.slice();
        if (profile) for (const p of profile.params) if (!names.includes(p.target)) names.push(p.target);
        if (profile) for (const h of profile.hidden || []) if (!names.includes(h)) names.push(h);
        list.textContent = '';
        items.clear();
        for (const [title, eye] of [['Eye', true], ['Face', false]]) {
            const shown = names.filter((n) => B.isEye(n) === eye && n.toLowerCase().includes(q) &&
                (grp === 'all' || (grp === 'eye') === eye && grp !== 'mapped' || (grp === 'mapped' && paramOf(n))));
            if (!shown.length) continue;
            list.append(B.el('div', { class: 'grp' }, title));
            for (const n of shown) {
                const mb = B.miniBar(n);
                const item = B.el('div', { class: 'item' + (n === sel ? ' sel' : ''), onclick: () => { location.hash = 'remap/' + encodeURIComponent(n); } },
                    B.el('span', { class: 'mapdot' + (isHidden(n) ? ' hid' : paramOf(n) ? ' on' : ''), title: isHidden(n) ? 'hidden' : paramOf(n) ? 'has a map' : 'pass-through' }),
                    B.el('span', { class: 'n', title: n }, n), mb);
                item.mb = mb;
                items.set(n, item);
                list.append(item);
            }
        }
        if (!items.size) list.append(B.el('div', { class: 'empty' }, B.S.names.length ? 'No match.' : 'Waiting for values...'));
    }

    async function getDefault(name) {
        if (!defaults.has(name)) defaults.set(name, await B.get('api/remap/default?target=' + encodeURIComponent(name)));
        return defaults.get(name);
    }

    async function openEditor(name, keepForm) {
        const ed = B.$('remap-editor');
        try { def = await getDefault(name); } catch (e) { B.fail(e); return; }
        if (sel !== name) return;
        const cur = paramOf(name);
        const value = cur || def;
        if (keepForm && form && editorName === name) {
            form.set(value);
            updateHeader();
            refreshCurve(value);
            return;
        }
        editorName = name;
        ed.textContent = '';
        const mirror = B.mirror(name);
        const head = B.el('div', { class: 'row', style: { marginBottom: '8px' } },
            B.el('h2', { style: { margin: 0 }, class: 'mono' }, name),
            B.el('span', { id: 'ed-badge', class: 'badge' }),
            B.el('span', { class: 'spacer' }),
            B.el('button', { id: 'ed-remove', class: 'danger', title: 'Remove the map, so the value passes through', onclick: removeMap }, 'Remove map'),
            B.el('button', { title: 'Set every field to its default', onclick: () => { form.set(def); send(form.value()); } }, 'Reset to default'),
            mirror && B.el('button', { title: 'Copy these settings to ' + mirror + ' (Left/Right swapped in sources)', onclick: () => copyToMirror(true) }, 'Copy to ' + mirror),
            mirror && B.el('label', { class: 'check', title: 'Apply each change to ' + mirror + ' too' },
                B.el('input', { type: 'checkbox', checked: linkLR, onchange: (e) => { linkLR = e.target.checked; try { localStorage.setItem('babble.linkLR', linkLR ? '1' : '0'); } catch (err) { /* No storage. */ } } }), 'link L/R'),
            B.el('label', { class: 'check', title: 'Do not send this signal to any output' },
                B.el('input', { id: 'ed-hidden', type: 'checkbox', checked: isHidden(name), onchange: (e) => setHidden(name, e.target.checked) }), 'hide output'));
        const mk = (id, title, h, extra) => {
            const c = B.el('canvas', { height: h });
            plots[id] = new B.Plot(c, extra);
            return B.el('div', { class: 'plotbox' }, B.el('div', { class: 't' }, B.el('span', {}, title), B.el('span', { id: 'pt-' + id, class: 'mono' })), c);
        };
        const plotsEl = B.el('div', { class: 'plots' },
            mk('curve', 'Transfer curve (input → output)', 200, { l: 34, b: 20 }),
            mk('trace', 'Trace (each step)', 200, { l: 34, b: 20 }),
            mk('time', 'Last 10 s (dashed raw, solid mapped)', 200, { l: 34, b: 20 }));
        form = B.buildForm(schema, value, {
            signed: B.isSigned(name), defaults: def, collapsed: [],
            onChange: (v) => { send(v); },
        });
        ed.append(head, plotsEl, form.el);
        updateHeader();
        refreshCurve(value);
    }

    function updateHeader() {
        const has = !!paramOf(sel);
        const b = B.$('ed-badge');
        if (!b) return;
        b.textContent = isHidden(sel) ? 'hidden' : has ? 'mapped' : 'pass-through (edit to add a map)';
        b.className = 'badge ' + (isHidden(sel) ? 'bad' : has ? 'ok' : '');
        B.$('ed-remove').disabled = !has;
    }

    // Sends one ParamMap (and its mirror when link L/R is on), at most 10 times per second.
    const send = B.throttle(async (v) => {
        const p = JSON.parse(JSON.stringify(v));
        p.target = sel;
        // A step that has no signal yet stays in the editor but is not sent.
        p.combines = (p.combines || []).filter((s) => s.source);
        try {
            const r = await B.api('PUT', 'api/remap/param', p);
            upsert(r.param || p);
            if (linkLR && B.mirror(sel)) await copyToMirror(false);
            updateHeader();
            renderListMarks();
            markDirty();
        } catch (e) { B.fail(e); }
        refreshCurve(p);
    }, 100);

    function upsert(p) {
        const i = profile.params.findIndex((x) => x.target === p.target);
        if (i >= 0) profile.params[i] = p; else profile.params.push(p);
    }

    function renderListMarks() {
        for (const [n, item] of items) {
            const d = item.firstChild;
            d.className = 'mapdot' + (isHidden(n) ? ' hid' : paramOf(n) ? ' on' : '');
        }
    }

    const swapLR = (s) => (s ? s.replace(/Left|Right/g, (m) => (m === 'Left' ? 'Right' : 'Left')) : s);

    async function copyToMirror(notify) {
        const m = B.mirror(sel);
        if (!m || !form) return;
        const p = JSON.parse(JSON.stringify(form.value()));
        p.target = m;
        p.source = swapLR(p.source);
        p.combines = (p.combines || []).filter((s) => s.source).map((s) => Object.assign({}, s, { source: swapLR(s.source) }));
        try {
            const r = await B.api('PUT', 'api/remap/param', p);
            upsert(r.param || p);
            renderListMarks();
            markDirty();
            if (notify) B.toast('Copied to ' + m);
        } catch (e) { B.fail(e); }
    }

    async function removeMap() {
        try {
            await B.api('DELETE', 'api/remap/param?target=' + encodeURIComponent(sel));
            if (linkLR && B.mirror(sel)) await B.api('DELETE', 'api/remap/param?target=' + encodeURIComponent(B.mirror(sel))).catch(() => {});
            await loadProfile();
            markDirty();
        } catch (e) { B.fail(e); }
    }

    async function setHidden(name, on) {
        const p = JSON.parse(JSON.stringify(profile));
        p.hidden = (p.hidden || []).filter((h) => h !== name);
        if (on) p.hidden.push(name);
        try { await B.api('PUT', 'api/remap', p); await loadProfile(); markDirty(); } catch (e) { B.fail(e); }
    }

    const refreshCurve = B.throttle(async (param) => {
        try {
            const p = JSON.parse(JSON.stringify(param));
            p.target = sel;
            p.combines = (p.combines || []).filter((s) => s.source);
            curve = await B.api('POST', 'api/remap/preview', { param: p, n: 96 });
        } catch (e) { curve = null; }
    }, 100);

    // Calibration.
    async function calibBegin() {
        const scope = B.$('calib-scope').value;
        let targets = [];
        if (scope === 'sel') {
            if (!sel) { B.toast('Select a signal first', true); return; }
            targets = [sel];
        } else if (scope === 'mapped') {
            targets = profile.params.map((p) => p.target);
            if (!targets.length) { B.toast('No mapped signals', true); return; }
        } else {
            targets = B.S.names.filter((n) => !B.isInternal(n));
        }
        try {
            const r = await B.api('POST', 'api/remap/calibrate', { action: 'begin', targets });
            showCalib(r);
        } catch (e) { B.fail(e); }
    }

    async function calibEnd(action) {
        try {
            const r = await B.api('POST', 'api/remap/calibrate', { action });
            showCalib(r);
            B.toast(action === 'end' ? 'Calibration applied to the input ranges' : 'Calibration cancelled');
            if (action === 'end') { await loadProfile(); markDirty(); }
        } catch (e) { B.fail(e); }
    }

    async function calibStatus() {
        try { showCalib(await B.get('api/remap/calibrate')); } catch (e) { /* No remap. */ }
    }

    function showCalib(r) {
        clearTimeout(calibTimer);
        const on = !!r.calibrating;
        B.$('calib-begin').disabled = on;
        B.$('calib-apply').disabled = !on;
        B.$('calib-cancel').disabled = !on;
        B.$('calib-state').textContent = on ? 'Recording: move through the full range of each value, then Apply. Apply uses p5..p95, so a blink or a glitch does not stretch the range.' : '';
        const box = B.$('calib-results');
        box.classList.toggle('hidden', !on);
        if (on) {
            box.textContent = '';
            const tb = B.el('tbody');
            for (const c of r.results || []) {
                const signed = B.isSigned(c.target), lo = signed ? -1 : 0;
                const a = c.p5 ?? c.min, b = c.p95 ?? c.max;
                const bar = B.el('span', { class: 'valbar', style: { width: '120px' } },
                    B.el('i', { style: { left: ((a - lo) / (1 - lo) * 100) + '%', width: Math.max(1, (b - a) / (1 - lo) * 100) + '%' } }));
                tb.append(B.el('tr', {}, B.el('td', { class: 'mono' }, c.target), B.el('td', { class: 'num' }, B.fmt(c.min)),
                    B.el('td', { class: 'num' }, B.fmt(a)), B.el('td', { class: 'num' }, B.fmt(c.p50 ?? NaN)),
                    B.el('td', { class: 'num' }, B.fmt(b)), B.el('td', { class: 'num' }, B.fmt(c.max)),
                    B.el('td', {}, bar), B.el('td', { class: 'num' }, c.samples)));
            }
            box.append(B.el('table', {}, B.el('thead', {}, B.el('tr', {}, ['Target', 'Min', 'p5', 'Median', 'p95', 'Max', 'p5..p95', 'Samples'].map((h) => B.el('th', {}, h)))), tb));
            if (B.active === 'remap') calibTimer = setTimeout(calibStatus, 400);
        }
    }

    // The eye link -------------------------------------------------------------------------------------------------
    let linkSchema = [], linkDefault = null, linkReco = null, linkForm = null;

    const sendLink = B.throttle(async (v) => {
        try {
            const r = await B.api('PUT', 'api/remap/eye_link', v);
            profile.eye_link = r.eye_link;
            markDirty();
        } catch (e) { B.fail(e); }
    }, 150);

    function renderLink() {
        const box = B.$('eyelink-form');
        if (!box || !profile || !linkSchema.length) return;
        const v = profile.eye_link || linkDefault || {};
        if (linkForm) { linkForm.set(v); return; }
        linkForm = B.buildForm(linkSchema, v, { defaults: linkDefault, onChange: (nv) => sendLink(JSON.parse(JSON.stringify(nv))) });
        box.textContent = '';
        box.append(linkForm.el);
    }

    async function setLink(v, msg) {
        try {
            const r = await B.api('PUT', 'api/remap/eye_link', v);
            profile.eye_link = r.eye_link;
            renderLink();
            markDirty();
            if (msg) B.toast(msg);
        } catch (e) { B.fail(e); }
    }

    // Eye calibration (gaze dots in VR, see train/eye_calib.h) -------------------------------------------------------
    let ec = null, ecKey = '';
    const ecAct = async (action, msg) => {
        try {
            await B.api('POST', 'api/eyecal', { action });
            if (msg) B.toast(msg);
        } catch (e) { B.fail(e); }
        // Using or removing a calibration changes the profile on the main loop a moment later.
        if (/^eye_(use|off|delete)/.test(action)) setTimeout(() => loadProfile().catch(() => {}), 500);
        ecLoad();
    };
    async function ecLoad() {
        const was = ec && ec.running;
        try { ec = await B.get('api/eyecal'); } catch (e) { ec = null; }
        // A finished run that helps is used at once, which changes the profile.
        if (was && ec && !ec.running) setTimeout(() => loadProfile().catch(() => {}), 500);
        ecRender();
    }
    const deg = (v) => v >= 0 ? v.toFixed(1) + '°' : '–';
    const when = (t) => t ? new Date(t * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '';

    function ecRender() {
        const box = B.$('ec-start').closest('div').parentElement;
        if (!ec) { box.classList.add('hidden'); return; }
        box.classList.remove('hidden');
        const run = ec.running, active = ec.profiles.find((p) => p.active);
        B.$('ec-start').disabled = run || !ec.available;
        B.$('ec-start').textContent = ec.profiles.length ? 'Calibrate again' : 'Calibrate';
        B.$('ec-stop').disabled = !run;
        B.$('ec-off').disabled = run || !active;
        const badge = B.$('ec-badge');
        badge.textContent = run ? 'running' : active ? 'on' : ec.profiles.length ? 'off' : '';
        badge.className = 'badge ' + (run ? 'warn' : active ? 'ok' : '');
        B.$('ec-state').textContent = !ec.available ? 'No gaze signals: is eye tracking on?' : '';
        B.$('ec-run').classList.toggle('hidden', !run);
        if (run) {
            const t = ec.target, dot = B.$('ec-dot');
            dot.setAttribute('cx', t.show ? t.yaw_deg : 0);
            dot.setAttribute('cy', t.show ? -t.pitch_deg : 0);
            dot.setAttribute('r', 1 + 1.5 * (t.show ? t.size : 0));
            dot.classList.toggle('rec', !!t.recording);
            B.$('ec-instr').textContent = ec.phase === 'waiting' ? 'Close the SteamVR dashboard to start' : ec.instruction;
            B.$('ec-step').textContent = `step ${Math.min(ec.step + 1, ec.steps)} of ${ec.steps} · ${ec.left_s.toFixed(1)} s`;
        }
        B.$('ec-msg').textContent = ec.message || (active ? `In use: ${active.name}` : '');
        B.$('ec-msg').className = ec.failed ? 'ec-bad' : 'muted';

        const key = JSON.stringify([ec.profiles, run]);
        if (key === ecKey) return;   // Rebuilding the table on every poll would eat clicks.
        ecKey = key;
        const rows = B.$('ec-rows');
        rows.textContent = '';
        B.$('ec-empty').hidden = ec.profiles.length > 0;
        for (const p of ec.profiles) {
            const what = [p.gaze ? 'gaze' : '', p.lids ? 'lids' : ''].filter(Boolean).join(', ');
            const err = p.error_before >= 0 ? `${deg(p.error_before)} → ${deg(p.error_after)}` : '–';
            rows.append(B.el('tr', { class: p.active ? 'active' : '' },
                B.el('td', { title: p.id }, p.name, ' ', p.active ? B.el('span', { class: 'badge ok' }, 'in use') : ''),
                B.el('td', {}, when(p.created)),
                B.el('td', { class: 'mono', title: p.error_after > p.error_before ? 'The calibration made the gaze worse' : '' }, err),
                B.el('td', {}, what),
                B.el('td', {},
                    B.el('button', { class: 'small primary', disabled: run || p.active,
                        onclick: () => {
                            if (!confirm(`Use "${p.name}"? It replaces the input ranges of the eye signals (Lid, Widen, Squint, X, Y) in this profile.`)) return;
                            ecAct('eye_use:' + p.id, `Using ${p.name}`);
                        } }, 'Use'),
                    B.el('button', { class: 'small', onclick: () => {
                        const name = prompt('Name:', p.name);
                        if (name !== null && name.trim() && name.trim() !== p.name) ecAct(`eye_rename:${p.id}:${name.trim()}`);
                    } }, 'Rename'),
                    B.el('button', { class: 'small danger', disabled: run, title: 'Delete this calibration',
                        onclick: () => {
                            if (confirm(`Delete "${p.name}"? This cannot be undone.${p.active ? ' The eye calibration is turned off.' : ''}`)) ecAct('eye_delete:' + p.id);
                        } }, '×'))));
        }
    }

    // Drawing.
    P.frame = () => {
        const S = B.S;
        for (const [n, item] of items) {
            const i = S.idx.get(n);
            if (i !== undefined) item.mb.update(S.raw[i], S.mapped[i]);
        }
        if (!sel || !form || editorName !== sel) return;
        const v = B.value(sel);
        drawCurve(v);
        drawTrace(v);
        drawTime();
    };

    function drawCurve(v) {
        const pl = plots.curve;
        if (!curve || !curve.points) return;
        const [x0, x1] = curve.x_range;
        const ys = curve.points.map((p) => p[1]);
        const signed = B.isSigned(sel);
        const y0 = Math.min(signed ? -1 : 0, ...ys, curve.y_range[0]), y1 = Math.max(1, ...ys, curve.y_range[1]);
        if (!pl.begin(x0, x1, y0, y1)) return;
        const ticks = (a, b) => [a, (a + b) / 2, b];
        pl.grid(ticks(x0, x1), ticks(y0, y1), (x) => +x.toFixed(2), (y) => +y.toFixed(2));
        pl.line([x0, x1], [x0, x1], pl.col.line, 1, [4, 4]);
        pl.line(curve.points.map((p) => p[0]), ys, pl.col.accent2, 2);
        if (v && v.trace) {
            const t = v.trace;
            pl.dot(t[0], t[5], 6, pl.col.accent, false);   // Unsmoothed output on the curve.
            pl.dot(t[0], t[7], 4, pl.col.accent, true);    // The final value after smoothing.
            B.$('pt-curve').textContent = `${B.fmt(t[0])} → ${B.fmt(t[7])}`;
        } else if (v) {
            pl.dot(v.raw, v.mapped, 5, pl.col.accent, true);
            B.$('pt-curve').textContent = `${B.fmt(v.raw)} → ${B.fmt(v.mapped)}`;
        }
    }

    function drawTrace(v) {
        const pl = plots.trace;
        const t = v && v.trace ? v.trace : null;
        const vals = t || [];
        const lo = Math.min(0, ...vals), hi = Math.max(1, ...vals);
        if (!pl.begin(0, STEPS.length, lo, hi)) return;
        pl.grid([], [lo, 0, hi].filter((x, i, a) => a.indexOf(x) === i), null, (y) => +y.toFixed(2));
        const g = pl.ctx;
        g.textAlign = 'center';
        g.textBaseline = 'top';
        STEPS.forEach((s, i) => {
            const x = pl.X(i + 0.15), w = pl.X(i + 0.85) - x;
            g.fillStyle = pl.col.muted;
            g.fillText(STEP_LABELS[i], x + w / 2, pl.h - pl.pad.b + 4);
            if (!t) return;
            const y = pl.Y(Math.max(t[i], lo)), y0 = pl.Y(0);
            g.fillStyle = i === STEPS.length - 1 ? pl.col.accent : i === 0 ? pl.col.raw : pl.col.accent2;
            g.fillRect(x, Math.min(y, y0), w, Math.max(1, Math.abs(y0 - y)));
        });
        B.$('pt-trace').textContent = t ? '' : 'pass-through (no trace)';
    }

    function drawTime() {
        const pl = plots.time;
        const now = performance.now();
        const r = B.series(sel, 'raw', 10, now), m = B.series(sel, 'mapped', 10, now);
        const signed = B.isSigned(sel);
        const all = r.v.concat(m.v).filter((x) => !isNaN(x));
        const lo = Math.min(signed ? -1 : 0, ...all), hi = Math.max(1, ...all);
        if (!pl.begin(-10, 0, lo, hi)) return;
        pl.grid([-10, -5, 0], [lo, (lo + hi) / 2, hi], (x) => x + 's', (y) => +y.toFixed(2));
        pl.line(r.t, r.v, pl.col.raw, 1.5, [4, 3]);
        pl.line(m.t, m.v, pl.col.mapped, 2);
    }
})();
