// Train page: the prompted recording of the personal face training, per-step redo, and the two trainers.
'use strict';

(() => {
    const P = B.pages.train = {};
    let st = null, lastSpoken = '';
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
        B.$('tr-new').onclick = () => {
            if (confirm('Start a new session? The current one stays on the headset, but new takes go to the new session.')) act('new_session');
        };
        B.$('tp-stop').onclick = () => act('stop', 'Stopped; earlier takes are kept');
        B.$('tc-train').onclick = () => act('train_and_use_correction');
        B.$('tc-use').onclick = () => act('use_correction', 'Correction on');
        B.$('tc-remove').onclick = () => act('remove_correction', 'Correction off');
        B.$('tm-train').onclick = () => act('train_model', 'Training started on the headset');
        B.$('tm-cancel').onclick = () => act('cancel_model');
        B.$('tm-use').onclick = () => act('use_model', 'Switching to the personal model');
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
        for (const id of ['tr-all', 'tr-missing', 'tr-poor', 'tr-new', 'tc-train', 'tc-use', 'tm-train']) B.$(id).disabled = recording || st.cnn_running;
        B.$('tr-session').textContent = st.session;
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
        const cb = B.$('tc-badge');
        cb.textContent = st.correction_active ? 'on' : st.correction_ready ? 'trained, off' : 'not trained';
        cb.className = 'badge ' + (st.correction_active ? 'ok' : '');
        B.$('tc-use').disabled = recording || !st.correction_ready || st.correction_active;
        B.$('tc-remove').disabled = !st.correction_active;
        B.$('tc-text').textContent = st.correction_ready ? `mean error after correction: ${st.correction_error.toFixed(3)}` : '';
        const mb = B.$('tm-badge');
        mb.textContent = !st.cnn_available ? 'unavailable' : st.cnn_running ? 'training' : st.cnn_model ? 'trained' : '';
        mb.className = 'badge ' + (st.cnn_running ? 'warn' : st.cnn_model ? 'ok' : '');
        B.$('tm-train').disabled = recording || st.cnn_running || !st.cnn_available;
        B.$('tm-cancel').disabled = !st.cnn_running;
        B.$('tm-use').disabled = st.cnn_running || !st.cnn_model;
        B.$('tm-bar').style.width = ((st.cnn_running ? st.cnn_progress : st.cnn_model ? 1 : 0) * 100).toFixed(0) + '%';
        B.$('tm-text').textContent = st.cnn_available ? st.cnn_text : st.cnn_unavailable;
        B.$('tr-message').textContent = st.message;
    }
})();
