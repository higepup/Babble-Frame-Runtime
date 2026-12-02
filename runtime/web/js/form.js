// Builds editors from the field schemas of the runtime (remap::param_schema(), oscr::route_schema()), so a new field
// on the C++ side shows up here without UI changes. Schema entry: {key, label, hint, group, kind, min, max, step,
// signed_min, options, labels, show_if}. Kinds: number, bool, choice, signal, text, points, one_euro, mappings,
// combine_list; an
// unknown kind falls back to an editor for the value's JSON type.
'use strict';

const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const pretty = (k) => k.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase());

// opts: {signed, defaults, onChange(value, key), skip: [keys], collapsed: [groups]}
B.buildForm = (schema, value, opts = {}) => {
    const v = clone(value) || {};
    const root = B.el('div', { class: 'form' });
    const groups = new Map();
    const fields = [];
    const skip = new Set(opts.skip || []);

    const changed = (key) => {
        refresh();
        if (opts.onChange) opts.onChange(v, key);
    };

    for (const f of schema) {
        if (skip.has(f.key)) continue;
        const gname = f.group || 'Other';
        if (!groups.has(gname)) {
            const fieldsEl = B.el('div', { class: 'fields' });
            const g = B.el('div', { class: 'form-group' + ((opts.collapsed || []).includes(gname) ? ' collapsed' : '') },
                B.el('h3', { onclick: () => g.classList.toggle('collapsed'), title: 'Show or hide' }, gname), fieldsEl);
            groups.set(gname, { el: g, fields: fieldsEl });
            root.append(g);
        }
        const fld = makeField(f, v, opts, changed);
        groups.get(gname).fields.append(fld.row);
        fields.push(fld);
    }

    function visible(f) {
        if (!f.show_if) return true;
        return Object.entries(f.show_if).every(([k, want]) =>
            Array.isArray(want) ? want.some((w) => same(w, v[k])) : same(want, v[k]));
    }
    function refresh() {
        for (const fld of fields) {
            fld.row.classList.toggle('hidden', !visible(fld.spec));
            if (opts.defaults) fld.lbl.classList.toggle('changed', !same(v[fld.spec.key], opts.defaults[fld.spec.key]));
        }
        for (const g of groups.values())
            g.el.classList.toggle('hidden', [...g.fields.children].every((c) => c.classList.contains('hidden')));
    }
    refresh();

    return {
        el: root,
        value: () => v,
        // Replaces the values without rebuilding the controls.
        set(nv) {
            for (const k of Object.keys(v)) delete v[k];
            Object.assign(v, clone(nv));
            for (const fld of fields) fld.load();
            refresh();
        },
    };
};

function makeField(f, v, opts, changed) {
    const key = f.key;
    const lbl = B.el('div', { class: 'lbl', title: (f.hint ? f.hint + '\n' : '') + 'Double-click to reset' }, f.label || pretty(key));
    const ctl = B.el('div', { class: 'ctl' });
    const row = B.el('div', { class: 'field' }, lbl, ctl);
    if (f.hint) row.append(B.el('div', { class: 'hint' }, f.hint));
    lbl.addEventListener('dblclick', () => {
        if (!opts.defaults || !(key in opts.defaults)) return;
        v[key] = clone(opts.defaults[key]);
        load();
        changed(key);
    });
    let kind = f.kind;
    if (!['number', 'bool', 'choice', 'signal', 'text', 'points', 'one_euro', 'mappings', 'combine_list'].includes(kind)) {
        const t = typeof v[key];
        kind = t === 'number' ? 'number' : t === 'boolean' ? 'bool' : t === 'string' ? 'text'
            : Array.isArray(v[key]) && v[key].every((p) => Array.isArray(p)) ? 'points'
            : v[key] && typeof v[key] === 'object' ? 'object' : 'json';
    }
    let load = () => {};

    if (kind === 'number') {
        const lo = opts.signed && f.signed_min !== undefined ? f.signed_min : (f.min ?? 0);
        const hi = f.max ?? 1, step = f.step ?? 0.01;
        const range = B.el('input', { type: 'range', min: lo, max: hi, step });
        const num = B.el('input', { type: 'number', step });
        load = () => {
            const x = Number(v[key] ?? 0);
            // Widen the slider when the value is outside of the schema's range.
            range.min = Math.min(lo, x);
            range.max = Math.max(hi, x);
            range.value = x;
            num.value = +x.toFixed(4);
        };
        range.addEventListener('input', () => { v[key] = +range.value; num.value = range.value; changed(key); });
        num.addEventListener('change', () => {
            if (num.value === '' || isNaN(+num.value)) { load(); return; }
            v[key] = +num.value; load(); changed(key);
        });
        // A slider over thousands of steps (a port number) is useless, so those get only the number box.
        if ((hi - lo) / step > 5000) num.style.width = '110px'; else ctl.append(range);
        ctl.append(num);
    } else if (kind === 'bool') {
        const cb = B.el('input', { type: 'checkbox' });
        load = () => { cb.checked = !!v[key]; };
        cb.addEventListener('change', () => { v[key] = cb.checked; changed(key); });
        ctl.append(B.el('label', { class: 'switch' }, cb, B.el('span')));
    } else if (kind === 'choice') {
        const sel = B.el('select');
        (f.options || []).forEach((o, i) =>
            sel.append(B.el('option', { value: JSON.stringify(o) }, (f.labels && f.labels[i]) || String(o))));
        load = () => {
            const s = JSON.stringify(v[key]);
            if (![...sel.options].some((o) => o.value === s)) sel.append(B.el('option', { value: s }, String(v[key])));
            sel.value = s;
        };
        sel.addEventListener('change', () => { v[key] = JSON.parse(sel.value); changed(key); });
        ctl.append(sel);
    } else if (kind === 'signal' || kind === 'text') {
        const inp = B.el('input', { type: 'text', placeholder: kind === 'signal' ? '(the target itself)' : '', spellcheck: false });
        load = () => { inp.value = v[key] ?? ''; };
        const commit = () => { if (v[key] !== inp.value) { v[key] = inp.value; changed(key); } };
        if (kind === 'signal') {
            B.signalPicker(inp, (n) => { inp.value = n; commit(); }, () => ['']);
            inp.addEventListener('change', commit);
        } else {
            inp.addEventListener('input', commit);
        }
        ctl.append(inp);
    } else if (kind === 'points') {
        const ed = pointsEditor(() => v[key] || [], (pts) => { v[key] = pts; load(); changed(key); });
        load = ed.draw;
        ctl.append(ed.el);
    } else if (kind === 'one_euro' || kind === 'object') {
        const box = B.el('div', { class: 'subfields' });
        load = () => {
            box.textContent = '';
            const obj = v[key] || {};
            for (const [k, x] of Object.entries(obj)) {
                if (typeof x === 'number') {
                    const n = B.el('input', { type: 'number', step: 0.01, value: x });
                    n.addEventListener('change', () => { v[key] = Object.assign({}, v[key], { [k]: +n.value }); changed(key); });
                    box.append(B.el('label', {}, pretty(k), n));
                } else if (typeof x === 'boolean') {
                    const c = B.el('input', { type: 'checkbox', checked: x });
                    c.addEventListener('change', () => { v[key] = Object.assign({}, v[key], { [k]: c.checked }); changed(key); });
                    box.append(B.el('label', { class: 'check' }, c, pretty(k)));
                }
            }
        };
        ctl.append(box);
    } else if (kind === 'combine_list') {
        const ed = combineEditor(f, () => v[key] || [], (list) => { v[key] = list; load(); changed(key); });
        load = ed.load;
        row.style.gridTemplateColumns = '1fr';
        ctl.append(ed.el);
    } else if (kind === 'mappings') {
        const ed = mappingsEditor(() => v[key] || [], (list) => { v[key] = list; load(); changed(key); });
        load = ed.load;
        row.style.gridTemplateColumns = '1fr';
        ctl.append(ed.el);
    } else {
        const ta = B.el('textarea', { rows: 3 });
        load = () => { ta.value = JSON.stringify(v[key], null, 1); };
        ta.addEventListener('change', () => {
            try { v[key] = JSON.parse(ta.value); ta.style.borderColor = ''; changed(key); } catch (e) { ta.style.borderColor = 'var(--bad)'; }
        });
        ctl.append(ta);
    }
    load();
    return { spec: f, row, lbl, load: () => load() };
}

// A canvas editor for curve points in 0..1: drag to move, double-click to add, right-click or double-click a point
// to remove. (0, 0) and (1, 1) are implicit.
function pointsEditor(get, set) {
    const canvas = B.el('canvas', { height: 180, title: 'Drag points. Double-click to add, right-click to remove.' });
    const plot = new B.Plot(canvas, { l: 28, r: 8, t: 8, b: 18 });
    const list = B.el('div', { class: 'muted mono', style: { fontSize: '11px' } });
    const wrap = B.el('div', { class: 'grow' }, canvas, B.el('div', { class: 'row' }, list, B.el('span', { class: 'spacer' }),
        B.el('button', { class: 'small', onclick: () => set([]) }, 'Clear'),
        B.el('button', { class: 'small', onclick: () => set([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]]) }, 'Linear 3')));
    let drag = -1;
    const pts = () => get().map((p) => [p[0], p[1]]);
    const draw = () => {
        const p = pts();
        list.textContent = p.length ? p.map((q) => `(${q[0].toFixed(2)}, ${q[1].toFixed(2)})`).join(' ') : 'no points (linear)';
        if (!plot.begin(0, 1, 0, 1)) { requestAnimationFrame(draw); return; }
        plot.grid([0, 0.25, 0.5, 0.75, 1], [0, 0.5, 1]);
        plot.line([0, 1], [0, 1], plot.col.line, 1, [4, 4]);
        const all = [[0, 0], ...p.slice().sort((a, b) => a[0] - b[0]), [1, 1]];
        plot.line(all.map((q) => q[0]), all.map((q) => q[1]), plot.col.accent2, 2);
        p.forEach((q, i) => plot.dot(q[0], q[1], i === drag ? 6 : 5, plot.col.accent2, true));
    };
    const toData = (e) => {
        const r = canvas.getBoundingClientRect();
        const x = (e.clientX - r.left - plot.pad.l) / (r.width - plot.pad.l - plot.pad.r);
        const y = 1 - (e.clientY - r.top - plot.pad.t) / (r.height - plot.pad.t - plot.pad.b);
        return [B.clamp(x, 0, 1), B.clamp(y, 0, 1)];
    };
    const hit = (e) => {
        const r = canvas.getBoundingClientRect();
        return pts().findIndex((q) => Math.hypot(plot.X(q[0]) - (e.clientX - r.left), plot.Y(q[1]) - (e.clientY - r.top)) < 9);
    };
    canvas.addEventListener('mousedown', (e) => { if (e.button === 0) { drag = hit(e); draw(); } });
    window.addEventListener('mousemove', (e) => {
        if (drag < 0) return;
        const p = pts();
        const [x, y] = toData(e);
        p[drag] = [+x.toFixed(3), +y.toFixed(3)];
        set(p);
    });
    window.addEventListener('mouseup', () => { if (drag >= 0) { drag = -1; draw(); } });
    canvas.addEventListener('dblclick', (e) => {
        const i = hit(e), p = pts();
        if (i >= 0) p.splice(i, 1); else p.push(toData(e).map((c) => +c.toFixed(3)));
        p.sort((a, b) => a[0] - b[0]);
        set(p);
    });
    canvas.addEventListener('contextmenu', (e) => {
        const i = hit(e);
        if (i < 0) return;
        e.preventDefault();
        const p = pts();
        p.splice(i, 1);
        set(p);
    });
    return { el: wrap, draw };
}

// A list editor for remap combine steps: each step is value = op(value so far, scale x signal), applied in order.
function combineEditor(f, get, set) {
    const ops = f.options || ['max', 'min', 'average', 'add', 'subtract', 'multiply'];
    const labels = f.labels || ops;
    const max = f.max_steps || 8;
    const body = B.el('div', { class: 'combine-steps' });
    const summary = B.el('div', { class: 'muted mono', style: { fontSize: '11px', marginTop: '4px', overflowWrap: 'anywhere' } });
    const addBtn = B.el('button', { class: 'small', onclick: () => set(get().concat([{ op: 'max', source: '', scale: 1, weight: 0.5 }])) }, 'Add step');
    const el = B.el('div', { class: 'grow' }, body,
        B.el('div', { class: 'row', style: { marginTop: '4px' } }, addBtn,
            B.el('span', { class: 'muted' }, 'Steps run top to bottom on the source value.')),
        summary);
    const fmtNum = (x) => +Number(x).toFixed(3);
    const describe = (list) => {
        let s = 'source';
        for (const st of list) {
            const sig = (st.scale !== undefined && +st.scale !== 1 ? fmtNum(st.scale) + '×' : '') + (st.source || '?');
            s = st.op === 'average' ? `avg(${s}, ${sig}; w ${fmtNum(st.weight ?? 0.5)})` : `${st.op}(${s}, ${sig})`;
        }
        return list.length ? '= ' + s : 'No steps: the source is used as it is.';
    };
    const load = () => {
        const list = get();
        body.textContent = '';
        list.forEach((st, i) => {
            const upd = (k, val) => { const l = clone(get()); l[i] = Object.assign({}, l[i], { [k]: val }); set(l); };
            const move = (d) => {
                const l = clone(get()), j = i + d;
                if (j < 0 || j >= l.length) return;
                [l[i], l[j]] = [l[j], l[i]];
                set(l);
            };
            const sel = B.el('select', { title: 'Operation' });
            ops.forEach((o, k) => sel.append(B.el('option', { value: o, selected: st.op === o }, labels[k] || o)));
            sel.addEventListener('change', () => upd('op', sel.value));
            const src = B.el('input', { value: st.source || '', placeholder: 'signal', spellcheck: false, style: { minWidth: '130px' }, title: 'The signal of this step' });
            src.addEventListener('change', () => upd('source', src.value.trim()));
            B.signalPicker(src, (n) => upd('source', n));
            const scale = B.el('input', { type: 'number', step: 0.05, value: st.scale ?? 1, title: 'Scale: multiplies the signal first', style: { width: '70px' } });
            scale.addEventListener('change', () => upd('scale', +scale.value));
            const weight = B.el('input', { type: 'number', step: 0.05, min: 0, max: 1, value: st.weight ?? 0.5, title: 'Average weight of this signal (0.5 = plain average)', style: { width: '70px' } });
            weight.addEventListener('change', () => upd('weight', B.clamp(+weight.value, 0, 1)));
            const wrap = B.el('span', { class: 'muted', style: { display: st.op === 'average' ? '' : 'none' } }, 'w ', weight);
            body.append(B.el('div', { class: 'row nowrap', style: { marginBottom: '4px' } },
                B.el('span', { class: 'muted mono', style: { width: '18px' } }, String(i + 1)), sel, B.el('span', { class: 'muted' }, '×'), scale, src, wrap,
                B.el('span', { class: 'spacer' }),
                B.el('button', { class: 'small', title: 'Move up', disabled: i === 0, onclick: () => move(-1) }, '↑'),
                B.el('button', { class: 'small', title: 'Move down', disabled: i === list.length - 1, onclick: () => move(1) }, '↓'),
                B.el('button', { class: 'small danger', title: 'Remove this step', onclick: () => { const l = clone(get()); l.splice(i, 1); set(l); } }, '×')));
        });
        addBtn.disabled = list.length >= max;
        summary.textContent = describe(list);
    };
    return { el, load };
}

// A table editor for OSC mappings: address, expression, scale, offset, type.
function mappingsEditor(get, set) {
    const body = B.el('tbody');
    const el = B.el('div', { class: 'grow' },
        B.el('div', { class: 'tablewrap', style: { maxHeight: '260px' } },
            B.el('table', {}, B.el('thead', {}, B.el('tr', {}, B.el('th', {}, 'Address'), B.el('th', {}, 'Expression'),
                B.el('th', {}, 'Scale'), B.el('th', {}, 'Offset'), B.el('th', {}, 'Type'), B.el('th'))), body)),
        B.el('div', { class: 'row', style: { marginTop: '4px' } },
            B.el('button', { class: 'small', onclick: () => set(get().concat([{ address: '/avatar/parameters/', expr: '', scale: 1, offset: 0, type: 'float' }])) }, 'Add mapping'),
            B.el('span', { class: 'muted' }, 'Expressions: signal, number, avg/max/min/sum(a, b...), sub, mul, inv, neg, abs, clamp, pos, negpart')));
    const load = () => {
        body.textContent = '';
        get().forEach((m, i) => {
            const upd = (k, val) => { const l = clone(get()); l[i] = Object.assign({}, l[i], { [k]: val }); set(l); };
            const txt = (k, w) => {
                const inp = B.el('input', { value: m[k] ?? '', spellcheck: false, style: { minWidth: w } });
                inp.addEventListener('change', () => upd(k, inp.value));
                return B.el('td', {}, inp);
            };
            const num = (k) => {
                const inp = B.el('input', { type: 'number', step: 0.1, value: m[k] ?? (k === 'scale' ? 1 : 0) });
                inp.addEventListener('change', () => upd(k, +inp.value));
                return B.el('td', {}, inp);
            };
            const sel = B.el('select', {}, ['float', 'bool', 'int'].map((t) => B.el('option', { selected: m.type === t }, t)));
            sel.addEventListener('change', () => upd('type', sel.value));
            const exprTd = txt('expr', '120px');
            B.signalPicker(exprTd.firstChild, (n) => upd('expr', n));
            body.append(B.el('tr', {}, txt('address', '220px'), exprTd, num('scale'), num('offset'), B.el('td', {}, sel),
                B.el('td', {}, B.el('button', { class: 'small danger', title: 'Delete', onclick: () => { const l = clone(get()); l.splice(i, 1); set(l); } }, '×'))));
        });
        if (!get().length) body.append(B.el('tr', {}, B.el('td', { colspan: 6, class: 'muted' }, 'No mappings.')));
    };
    return { el, load };
}

// The mapping editors call set() and expect the form to rebuild the rows.
B.formUtil = { clone, same, pretty };
