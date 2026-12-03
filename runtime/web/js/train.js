// Train page: recording sets, the prompted recording of the personal face training, per-step redo, the two trainers
// and the library of trained models.
'use strict';

(() => {
    const P = B.pages.train = {};
    let st = null, lastSpoken = '', setsKey = '', libKey = '';
    const PHASES = { prep: 'Get ready', relax: 'Relax', ramp: 'Now', hold: 'Hold it', release: 'Relax again' };

    const act = async (action, msg) => {
        try {
            await B.api('POST', 'api/train', { action });
            if (msg) B.toast(msg);
        } catch (e) { B.fail(e); }
        load();
    };

    P.init = () => {
        B.$('tr-all').onclick = () => act('record_all', 'Recording every step');
        B.$('tr-missing').onclick = () => act('record_missing', 'Recording the missing steps');
        B.$('tr-poor').onclick = () => {
            const ids = (st ? st.steps : []).filter((s) => s.recorded && s.quality < 0.4).map((s) => s.id);
            if (!ids.length) { B.toast('No poor steps'); return; }
            act('record:' + ids.join(','), `Recording ${ids.length} steps again`);
        };
        // Recording sets. An empty name lets the runtime pick a dated one.
        B.$('ts-pick').onchange = () => act('open_set:' + B.$('ts-pick').value);
        B.$('ts-new').onclick = () => {
            const name = prompt('Name of the new recording set (empty = a dated name). New takes go to it; the open set is kept.', '');
            if (name !== null) act('new_set:' + name.trim());
        };
        B.$('ts-copy').onclick = () => {
            const name = prompt(`Save a copy of "${st.set}" as:`, '');
            if (name !== null) act('copy_set:' + name.trim());
        };
        B.$('ts-rename').onclick = () => {
            const name = prompt(`Rename "${st.set}" to:`, st.set);
            if (name !== null && name.trim() && name.trim() !== st.set) act('rename_set:' + name.trim());
        };
        B.$('ts-delete').onclick = () => {
            if (confirm(`Delete the recording set "${st.set}" and all its takes? Models trained from it stay in the library.`)) act('delete_set:' + st.set);
        };
        B.$('tl-thisset').onchange = () => { libKey = ''; render(); };
        B.$('tp-stop').onclick = () => act('stop', 'Stopped; earlier takes are kept');
        B.$('tc-train').onclick = () => act('train_and_use_correction');
        B.$('tc-train-only').onclick = () => act('train_correction');
        B.$('tc-remove').onclick = () => act('remove_correction', 'Correction off');
        B.$('tm-train').onclick = () => act('train_model', 'Training started on the headset');
        B.$('tm-cancel').onclick = () => act('cancel_model');
        B.$('tm-builtin').onclick = () => act('use_builtin_model', 'Switching to the built-in model');
        try { B.$('tp-voice').checked = localStorage.getItem('babble.trainVoice') === '1'; } catch (e) { /* No storage. */ }
        B.$('tp-voice').onchange = () => { try { localStorage.setItem('babble.trainVoice', B.$('tp-voice').checked ? '1' : '0'); } catch (e) { /* No storage. */ } };
        // Fast while recording (for the countdown), slower when idle.
        B.poll('train', () => (st && st.phase !== 'idle') || Date.now() % 1000 < 260 ? load() : null, 250);
    };

    P.show = load;

    async function load() {
        let r;
        try { r = await B.get('api/train'); } catch (e) {
            B.$('train-unavailable').hidden = false;
            B.$('train-main').hidden = true;
            return;
        }
        st = r;
        B.$('train-unavailable').hidden = true;
        B.$('train-main').hidden = false;
        render();
    }

    function speak(text) {
        if (!B.$('tp-voice').checked || !window.speechSynthesis || text === lastSpoken) return;
        lastSpoken = text;
        try { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(text)); } catch (e) { /* No speech. */ }
    }

    function render() {
        const recording = st.phase !== 'idle';
        B.$('train-prompt').hidden = !recording;
        if (recording) {
            B.$('tp-phase').textContent = PHASES[st.phase] || st.phase;
            B.$('tp-instr').textContent = st.phase === 'relax' || st.phase === 'release' ? 'Relax your face' : st.instruction;
            B.$('tp-step').textContent = st.step_label;
            B.$('tp-queue').textContent = `step ${st.queue_pos} of ${st.queue_len}`;
            B.$('tp-left').textContent = st.phase_left_s.toFixed(1) + ' s';
            B.$('tp-bar').style.width = (st.label * 100).toFixed(0) + '%';
            B.$('tp-frames').hidden = st.frames_ok;
            speak(st.phase === 'prep' ? 'Next: ' + st.instruction : st.phase === 'ramp' ? 'Now' : st.phase === 'release' ? 'Relax' : lastSpoken);
        } else {
            lastSpoken = '';
        }
        for (const id of ['tr-all', 'tr-missing', 'tr-poor', 'tc-train', 'tc-train-only', 'tm-train']) B.$(id).disabled = recording || st.cnn_running;
        for (const id of ['ts-pick', 'ts-new', 'ts-copy']) B.$(id).disabled = recording;
        B.$('ts-rename').disabled = recording || st.set === 'default';
        B.$('ts-delete').disabled = recording || st.set === 'default';
        B.$('tr-session').textContent = st.set;
        B.$('ts-base').textContent = modelName(st.base_model);
        renderSets();
        renderLibrary(recording);
        const done = st.steps.filter((s) => s.recorded).length;
        B.$('tr-count').textContent = `${done} of ${st.steps.length} steps recorded`;

        // The steps, by group, each with Record / Redo and Forget; a whole group can be redone.
        const box = B.$('tr-steps');
        box.textContent = '';
        const groups = new Map();
        for (const s of st.steps) {
            if (!groups.has(s.group)) groups.set(s.group, []);
            groups.get(s.group).push(s);
        }
        for (const [name, steps] of groups) {
            const g = B.el('div', { class: 'train-group panel', style: { margin: 0 } });
            g.append(B.el('h3', {}, name, B.el('span', { class: 'spacer' }),
                B.el('button', { class: 'small', disabled: recording, title: 'Record every step of this group again',
                    onclick: () => act('record:' + steps.map((s) => s.id).join(','), `Recording ${name}`) }, 'Redo group')));
            for (const s of steps) {
                const q = s.quality, qc = q >= 0.7 ? 'good' : q >= 0.4 ? 'ok' : 'poor';
                const info = st.routine && st.routine.steps ? st.routine.steps.find((x) => x.id === s.id) : null;
                g.append(B.el('div', { class: 'train-step', title: info ? info.instruction : s.label },
                    B.el('span', { class: s.recorded ? 'ok' : 'muted' }, s.recorded ? '✓' : '·'),
                    B.el('span', {}, s.label, s.recorded ? B.el('span', { class: 'muted' }, ` ${s.samples} frames`) : ''),
                    s.recorded ? B.el('span', { class: 'q ' + qc, title: 'How well the current model already follows this take (low = the model misses it: worth training, or the take went wrong)' }, Math.round(q * 100) + '%') : B.el('span'),
                    B.el('button', { class: 'small', disabled: recording, onclick: () => act('record:' + s.id) }, s.recorded ? 'Redo' : 'Record'),
                    B.el('button', { class: 'small danger', disabled: recording || !s.recorded, title: 'Delete this take', onclick: () => act('forget:' + s.id) }, '×')));
            }
            box.append(g);
        }

        // Trainers.
        const active = st.models.find((m) => m.id === st.active_correction);
        const cb = B.$('tc-badge');
        cb.textContent = st.correction_active ? 'on' : st.correction_ready ? 'trained, off' : 'not trained';
        cb.className = 'badge ' + (st.correction_active ? 'ok' : '');
        B.$('tc-remove').disabled = !st.correction_active;
        B.$('tc-text').textContent = (active ? `in use: ${active.name}` : st.correction_active ? 'in use: a correction from an older version' : '') +
            (st.correction_ready ? `${active || st.correction_active ? ' · ' : ''}this set's newest: mean error ${st.correction_error.toFixed(3)}` : '');
        const mb = B.$('tm-badge');
        mb.textContent = !st.cnn_available ? 'unavailable' : st.cnn_running ? 'training' : st.cnn_model ? 'trained' : '';
        mb.className = 'badge ' + (st.cnn_running ? 'warn' : st.cnn_model ? 'ok' : '');
        B.$('tm-train').disabled = recording || st.cnn_running || !st.cnn_available;
        B.$('tm-cancel').disabled = !st.cnn_running;
        B.$('tm-builtin').disabled = !st.base_model.startsWith('custom:');
        B.$('tm-bar').style.width = ((st.cnn_running ? st.cnn_progress : st.cnn_model ? 1 : 0) * 100).toFixed(0) + '%';
        B.$('tm-text').textContent = st.cnn_available ? st.cnn_text : st.cnn_unavailable;
        B.$('tr-message').textContent = st.message;
    }

    // "builtin:<file>" / "custom:<file>" as words; a personal model from the library by its name.
    function modelName(base) {
        if (!base) return 'unknown';
        const [kind, ...rest] = base.split(':');
        const file = rest.join(':');
        if (kind === 'builtin') return 'built-in';
        const m = /^personal-(.+)\.onnx$/.exec(file);
        const lib = m && st ? st.models.find((x) => x.id === m[1]) : null;
        return lib ? lib.name : file || base;
    }

    const when = (t) => t ? new Date(t * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '';

    function renderSets() {
        const key = JSON.stringify([st.set, st.sets]);
        if (key === setsKey) return;   // Rebuilding the list would close it while it is open.
        setsKey = key;
        const pick = B.$('ts-pick');
        pick.textContent = '';
        for (const s of st.sets) {
            const o = B.el('option', { value: s.name }, `${s.name} (${s.steps} steps${s.modified ? ', ' + when(s.modified) : ''})`);
            o.selected = s.name === st.set;
            pick.append(o);
        }
    }

    function renderLibrary(recording) {
        const only = B.$('tl-thisset').checked;
        const models = st.models.filter((m) => !only || m.set === st.set);
        const key = JSON.stringify([models, recording, st.cnn_running, only]);
        if (key === libKey) return;
        libKey = key;
        const rows = B.$('tl-rows');
        rows.textContent = '';
        B.$('tl-empty').hidden = models.length > 0;
        for (const m of models) {
            const isCorr = m.kind === 'correction';
            const result = isCorr ? `error ${B.fmt(m.error_before)} → ${B.fmt(m.error_after)}` : m.val_loss ? `val loss ${B.fmt(m.val_loss, 4)}` : '';
            const notes = [];
            if (m.active) notes.push(B.el('span', { class: 'badge ok' }, 'in use'));
            const sets = st.sets.map((s) => s.name);
            rows.append(B.el('tr', { class: m.active ? 'active' : '' },
                B.el('td', { title: m.id }, m.name, ' ', ...notes),
                B.el('td', {}, isCorr ? 'correction' : 'personal model'),
                B.el('td', {}, sets.includes(m.set) ? m.set : B.el('span', { class: 'muted', title: 'This set was deleted' }, m.set + ' (deleted)'),
                    B.el('div', { class: 'muted' }, `${m.steps.length} steps${m.frames ? ', ' + m.frames + ' frames' : ''}`)),
                B.el('td', {}, when(m.created)),
                B.el('td', { class: 'mono' }, result),
                B.el('td', {},
                    B.el('button', { class: 'small primary', disabled: recording || m.active || (!isCorr && st.cnn_running),
                        onclick: () => {
                            const personalNow = st.base_model.startsWith('custom:');
                            if (isCorr && personalNow && !confirm('Corrections work with the built-in face model, so this switches back to it from your personal model. Continue?')) return;
                            if (!isCorr && st.correction_active && !confirm('Corrections work with the built-in face model only, so the correction is turned off. Continue?')) return;
                            act('use_model:' + m.id, `Using ${m.name}`);
                        } }, 'Use'),
                    B.el('button', { class: 'small', onclick: () => {
                        const name = prompt('Name:', m.name);
                        if (name !== null && name.trim() && name.trim() !== m.name) act(`rename_model:${m.id}:${name.trim()}`);
                    } }, 'Rename'),
                    B.el('button', { class: 'small danger', disabled: m.active && !isCorr, title: m.active && !isCorr ? 'Switch to another model first' : 'Delete this model',
                        onclick: () => {
                            if (confirm(`Delete "${m.name}"? This cannot be undone.${m.active ? ' The correction is turned off.' : ''}`)) act('delete_model:' + m.id);
                        } }, '×'))));
        }
    }
})();
