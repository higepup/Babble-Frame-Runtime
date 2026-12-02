// Start-up: theme, tabs with hash routing (#live, #remap/<signal>, #osc, #debug), runtime info and the stream.
'use strict';

(() => {
    const themeBtn = B.$('theme-btn');
    const setTheme = (t) => {
        document.documentElement.dataset.theme = t;
        try { localStorage.setItem('babble.theme', t); } catch (e) { /* No storage. */ }
        B.Plot._c = null;   // The plot colors come from the CSS variables.
        themeBtn.textContent = t === 'light' ? 'Dark' : 'Light';
        B.requestFrame();
    };
    themeBtn.textContent = document.documentElement.dataset.theme === 'light' ? 'Dark' : 'Light';
    themeBtn.onclick = () => setTheme(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light');

    const show = (page, arg) => {
        if (!B.pages[page]) page = 'live';
        const prev = B.active;
        if (prev !== page && B.pages[prev] && B.pages[prev].hide) B.pages[prev].hide();
        B.active = page;
        for (const b of B.$('tabs').children) b.classList.toggle('active', b.dataset.page === page);
        for (const s of document.querySelectorAll('.page')) s.classList.toggle('active', s.id === 'page-' + page);
        if (prev !== page || !show.done) {
            show.done = true;
            const p = B.pages[page];
            if (p.show) Promise.resolve(p.show()).then(() => { if (arg && p.select) p.select(arg); }).catch(B.fail);
        } else if (arg && B.pages[page].select) {
            B.pages[page].select(arg);
        }
        B.requestFrame();
    };
    const route = () => {
        const [page, arg] = location.hash.replace(/^#/, '').split('/');
        show(page || 'live', arg ? decodeURIComponent(arg) : null);
    };
    B.$('tabs').addEventListener('click', (e) => {
        const b = e.target.closest('button');
        if (b) location.hash = b.dataset.page;
    });
    window.addEventListener('hashchange', route);

    // Keep the connection indicator fresh even when no data arrives.
    setInterval(B.updateConn, 500);
    // Redraw the graphs at the display rate while the stream is quiet (e.g. after a pause).
    setInterval(() => B.requestFrame(), 250);

    (async () => {
        try {
            B.info = await B.get('api/info');
        } catch (e) {
            B.fail(e.status === 401 ? 'Wrong or missing token: open this page as http://<headset>:8099/?token=...' : e);
            B.info = { features: {} };
        }
        B.$('hdr-version').textContent = [B.info.version, B.info.profile].filter(Boolean).join(' · ');
        for (const p of Object.values(B.pages)) if (p.init) { try { p.init(); } catch (e) { console.error(e); } }
        if (B.info.features.values) B.startStream();
        route();
    })();
})();
