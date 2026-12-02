// Live page: camera previews, gaze, and every signal as raw vs mapped bars.
'use strict';

(() => {
    const P = B.pages.live = {};
    const BLANK = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
    const rows = new Map();
    let gaze, camViews = [], camRetry = 0, summary = {};

    P.init = () => {
        gaze = new B.Plot(B.$('gaze'), { l: 30, r: 10, t: 10, b: 20 });
        B.$('live-filter').addEventListener('input', applyFilter);
        B.$('live-internal').addEventListener('change', applyFilter);
        B.$('cam-fps').addEventListener('change', () => { stopCams(); startCams(); });
        B.$('cam-pause').addEventListener('change', () => { stopCams(); startCams(); });
        B.listeners.names.push(build);
        const box = B.$('live-summary');
        for (const [k, label] of [['rate', 'Stream rate'], ['signals', 'Signals'], ['mapped', 'With a map'],
                                  ['changed', 'Changed by mapping'], ['seq', 'Update #'], ['calib', 'Calibration']]) {
            const v = B.el('div', { style: { fontSize: '20px', fontWeight: 600 } }, '-');
            box.append(B.el('div', {}, B.el('div', { class: 'muted' }, label), v));
            summary[k] = v;
        }
    };

    function build() {
        const eye = B.$('live-eye'), face = B.$('live-face');
        eye.textContent = '';
        face.textContent = '';
        rows.clear();
        for (const n of B.S.names) {
            const r = B.sigRow(n);
            r.addEventListener('click', () => { location.hash = 'remap/' + encodeURIComponent(n); });
            r.style.cursor = 'pointer';
            (B.isEye(n) ? eye : face).append(r);
            rows.set(n, r);
        }
        applyFilter();
    }

    function applyFilter() {
        const q = B.$('live-filter').value.toLowerCase(), internal = B.$('live-internal').checked;
        for (const [n, r] of rows)
            r.classList.toggle('hidden', !n.toLowerCase().includes(q) || (!internal && B.isInternal(n)));
    }

    async function startCams() {
        clearTimeout(camRetry);
        if (B.active !== 'live') return;
        if (!B.info.features.camera) { B.$('live-cams-panel').classList.add('hidden'); return; }
        B.$('live-cams-panel').classList.remove('hidden');
        try {
            camViews = (await B.get('api/camera')).views || [];
        } catch (e) {
            camViews = [];
        }
        const box = B.$('cams');
        box.textContent = '';
        if (!camViews.length) {
            box.append(B.el('div', { class: 'empty' }, 'No camera frames yet.'));
            camRetry = setTimeout(startCams, 3000);
            return;
        }
        const fps = B.$('cam-fps').value, paused = B.$('cam-pause').checked;
        for (const v of camViews) {
            // A paused view shows one still frame instead of the stream, so it does not hold a connection.
            const src = B.url(`api/camera/${encodeURIComponent(v)}.${paused ? 'jpg?t=' + Date.now() : 'mjpg?fps=' + fps}`);
            const img = B.el('img', { alt: v, src });
            img.addEventListener('error', () => {
                if (B.active === 'live' && img.isConnected) { clearTimeout(camRetry); camRetry = setTimeout(() => { stopCams(); startCams(); }, 2000); }
            });
            box.append(B.el('div', { class: 'cam' }, img, B.el('span', { class: 'label' }, v)));
        }
    }

    // Closes the MJPEG streams: browsers allow only about 6 connections per host.
    function stopCams() {
        clearTimeout(camRetry);
        for (const img of B.$('cams').querySelectorAll('img')) { img.src = BLANK; img.remove(); }
    }

    P.show = () => startCams();
    P.hide = () => stopCams();

    function drawGaze() {
        if (!gaze.begin(-1, 1, -1, 1)) return;
        gaze.grid([-1, -0.5, 0, 0.5, 1], [-1, -0.5, 0, 0.5, 1]);
        const c = gaze.col;
        const now = performance.now();
        [['Left', c.accent], ['Right', c.accent2]].forEach(([side, col]) => {
            const x = B.value(side + 'EyeX'), y = B.value(side + 'EyeY');
            if (!x || !y) return;
            const tx = B.series(side + 'EyeX', 'mapped', 0.6, now), ty = B.series(side + 'EyeY', 'mapped', 0.6, now);
            const n = Math.min(tx.v.length, ty.v.length);
            gaze.line(tx.v.slice(-n), ty.v.slice(-n), col + '66', 1.5);
            gaze.dot(x.raw, y.raw, 7, col, false);
            gaze.dot(x.mapped, y.mapped, 5, col, true);
            const lid = B.value(side + 'EyeLid');
            if (lid) {
                const g = gaze.ctx;
                g.fillStyle = c.muted;
                g.textAlign = side === 'Left' ? 'left' : 'right';
                g.textBaseline = 'top';
                g.fillText(`${side} lid ${B.fmt(lid.raw, 2)} → ${B.fmt(lid.mapped, 2)}`,
                    side === 'Left' ? gaze.pad.l + 4 : gaze.w - gaze.pad.r - 4, gaze.pad.t + 2);
            }
        });
    }

    P.frame = () => {
        const S = B.S;
        for (let i = 0; i < S.names.length; i++) {
            const r = rows.get(S.names[i]);
            if (r && !r.classList.contains('hidden')) r.update(S.raw[i], S.mapped[i], S.hasMap[i]);
        }
        drawGaze();
        let mapped = 0, changed = 0;
        for (let i = 0; i < S.names.length; i++) {
            if (S.hasMap[i]) mapped++;
            if (Math.abs(S.raw[i] - S.mapped[i]) > 0.005) changed++;
        }
        summary.rate.textContent = S.rate.toFixed(0) + ' Hz';
        summary.signals.textContent = S.names.length;
        summary.mapped.textContent = mapped;
        summary.changed.textContent = changed;
        summary.seq.textContent = S.seq;
        summary.calib.textContent = S.calibrating ? 'running' : 'off';
    };
})();
