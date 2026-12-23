// ERIG project page: one document shown as an article, as slides, or as a poster.
(() => {
  'use strict';
  const root = document.documentElement;
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const main = $('#doc');
  const blocks = $$('.block', main);
  const slides = blocks.filter(b => !b.classList.contains('only-article-block'));
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const MODES = ['article', 'slides', 'poster'];
  let mode = 'article';
  let slide = 0;

  // ---------------------------------------------------------------- theme
  const themeButton = $('#theme');
  const systemDark = matchMedia('(prefers-color-scheme: dark)');
  let chosen = null;
  try { const t = localStorage.getItem('erig-theme'); if (t === 'light' || t === 'dark') chosen = t; } catch { /* storage is optional */ }
  const applyTheme = t => {
    root.dataset.theme = t;
    $('meta[name="theme-color"]').content = t === 'dark' ? '#14151a' : '#ffffff';
    themeButton.setAttribute('aria-label', t === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  };
  applyTheme(chosen || (systemDark.matches ? 'dark' : 'light'));
  systemDark.addEventListener('change', () => { if (!chosen) applyTheme(systemDark.matches ? 'dark' : 'light'); });
  themeButton.addEventListener('click', () => {
    chosen = root.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(chosen);
    try { localStorage.setItem('erig-theme', chosen); } catch { /* optional */ }
  });

  // ---------------------------------------------------------------- toast
  const toastEl = $('#toast');
  let toastTimer;
  function toast(text) {
    toastEl.textContent = text;
    toastEl.classList.add('on');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('on'), 2400);
  }

  // ---------------------------------------------------------------- table of contents and reading progress
  const toc = $('#toc');
  blocks.slice(1).forEach(b => {
    const a = document.createElement('a');
    a.href = `#${b.id}`;
    a.textContent = b.dataset.title;
    a.dataset.for = b.id;
    toc.append(a);
  });
  const progress = $('#progress-bar');
  function onScroll() {
    if (mode !== 'article') return;
    const max = document.documentElement.scrollHeight - innerHeight;
    progress.style.width = `${max > 0 ? Math.min(100, scrollY / max * 100) : 0}%`;
    let current = blocks[0];
    for (const b of blocks) if (b.getBoundingClientRect().top <= 140) current = b;
    $$('a', toc).forEach(a => a.classList.toggle('on', a.dataset.for === current.id));
  }
  addEventListener('scroll', onScroll, {passive: true});

  // Sections fade in the first time they are scrolled into view.
  if ('IntersectionObserver' in window && !reduced) {
    root.classList.add('reveal');
    const io = new IntersectionObserver(entries => entries.forEach(e => {
      if (e.isIntersecting) { e.target.classList.add('in-view'); io.unobserve(e.target); }
    }), {rootMargin: '0px 0px -12% 0px'});
    blocks.forEach(b => io.observe(b));
    // Safety net: never leave a section hidden if the observer does not fire.
    setTimeout(() => blocks.forEach(b => { if (b.getBoundingClientRect().top < innerHeight) b.classList.add('in-view'); }), 1200);
  }

  // ---------------------------------------------------------------- scaling of the fixed-size slide and poster canvases
  function fit() {
    const barH = $('#bar').offsetHeight;
    const presenting = root.classList.contains('presenting');
    let s = 1;
    // While presenting, the top bar is hidden and the view fills the whole screen.
    if (mode === 'slides') s = presenting ? Math.min(innerWidth / 1280, innerHeight / 720) : Math.min((innerWidth - 32) / 1280, (innerHeight - barH - 84) / 720);
    if (mode === 'poster') s = presenting ? Math.min(innerWidth / 2400, innerHeight / 1200) : Math.min((innerWidth - 32) / 2400, 1);
    root.style.setProperty('--s', String(Math.max(0.1, s)));
    // While presenting, the slide canvas takes the shape of the screen, so that no empty band is left on
    // screens that are not 16:9. The limits keep the layout sound on very tall or very wide windows.
    const fill = presenting && mode === 'slides';
    root.style.setProperty('--slide-w', (fill ? Math.min(1720, innerWidth / s) : 1280) + 'px');
    root.style.setProperty('--slide-h', (fill ? Math.min(960, innerHeight / s) : 720) + 'px');
  }
  addEventListener('resize', fit);

  // ---------------------------------------------------------------- slides
  const count = $('#count'), prev = $('#prev'), next = $('#next'), deckNav = $('#deck-nav');
  function showSlide(i, animate = true) {
    const target = Math.max(0, Math.min(slides.length - 1, i));
    // At either end of the deck, Next or Previous does nothing.
    if (target === slide && slides[slide].classList.contains('is-active')) return;
    slide = target;
    blocks.forEach(b => b.classList.remove('is-active', 'enter'));
    const current = slides[slide];
    current.classList.add('is-active', 'in-view');
    if (animate && !reduced) { void current.offsetWidth; current.classList.add('enter'); }
    gotoBox.value = String(slide + 1);
    $('#total').textContent = String(slides.length);
    prev.disabled = slide === 0;
    next.disabled = slide === slides.length - 1;
    progress.style.width = `${(slide + 1) / slides.length * 100}%`;
    if (mode === 'slides') history.replaceState(null, '', url('slides', current.id));
  }
  // The slide number is editable: type a number and press Enter to jump there.
  const gotoBox = $('#goto');
  gotoBox.addEventListener('focus', () => gotoBox.select());
  gotoBox.addEventListener('keydown', e => {
    if (e.key === 'Enter') gotoBox.blur();
    else if (e.key === 'Escape') { gotoBox.value = String(slide + 1); gotoBox.blur(); e.stopPropagation(); }
  });
  gotoBox.addEventListener('change', () => {
    const n = parseInt(gotoBox.value, 10);
    if (Number.isFinite(n)) showSlide(n - 1);
    gotoBox.value = String(slide + 1);
  });
  prev.addEventListener('click', () => showSlide(slide - 1));
  next.addEventListener('click', () => showSlide(slide + 1));
  let touchX = null;
  main.addEventListener('touchstart', e => { touchX = e.touches[0].clientX; }, {passive: true});
  main.addEventListener('touchend', e => {
    if (mode !== 'slides' || touchX === null) return;
    const dx = e.changedTouches[0].clientX - touchX;
    if (Math.abs(dx) > 50) showSlide(slide + (dx < 0 ? 1 : -1));
    touchX = null;
  }, {passive: true});

  // ---------------------------------------------------------------- view switching
  function url(m, id) {
    const u = new URL(location.href);
    if (m === 'article') u.searchParams.delete('view'); else u.searchParams.set('view', m);
    u.hash = id && id !== 'top' ? id : '';
    return u.toString();
  }
  function nearestBlock() {
    let best = blocks[0];
    for (const b of blocks) if (b.getBoundingClientRect().top <= innerHeight * 0.4) best = b;
    return best;
  }
  function apply(m, anchor) {
    const from = mode;
    mode = m;
    root.dataset.mode = m;
    $$('[data-set-mode]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.setMode === m)));
    deckNav.hidden = m !== 'slides';
    blocks.forEach(b => { if (m === 'poster' && b.hasAttribute('data-area')) { b.tabIndex = 0; b.setAttribute('aria-label', `${b.dataset.title || 'Title'}, open as slide`); } else { b.removeAttribute('tabindex'); b.removeAttribute('aria-label'); } });
    setPageRule();
    // Slides offer the PowerPoint file shown at WACV, and the poster offers its PDF.
    const dl = $('#download');
    dl.href = m === 'poster' ? 'assets/files/ERIG_WACV2027_poster.pdf' : 'assets/files/ERIG_WACV2027_slides.pptx';
    dl.textContent = m === 'poster' ? 'WACV PDF' : 'WACV PPTX';
    dl.title = m === 'poster' ? 'Open the poster presented at WACV as a PDF in a new tab' : 'Download the slides presented at WACV as a PowerPoint file';
    // A PDF opens in a new tab. A PowerPoint file cannot be shown by the browser, so it downloads.
    if (m === 'poster') { dl.removeAttribute('download'); dl.target = '_blank'; dl.rel = 'noopener'; }
    else { dl.setAttribute('download', ''); dl.removeAttribute('target'); dl.removeAttribute('rel'); }
    blocks.forEach(b => b.classList.remove('is-active', 'enter'));
    fit();
    if (m === 'slides') {
      const i = slides.indexOf(anchor);
      showSlide(i >= 0 ? i : 0, false);
      scrollTo(0, 0);
    } else if (m === 'poster') {
      scrollTo(0, 0);
      blocks.forEach(b => b.classList.add('in-view'));
      progress.style.width = '0';
      if (!posterHintShown) { posterHintShown = true; setTimeout(() => toast('Click a panel to open its slide'), 1400); }
    } else {
      const target = from === 'slides' ? slides[slide] : anchor;
      if (target && target !== blocks[0]) target.scrollIntoView({behavior: 'instant', block: 'start'});
      else scrollTo(0, 0);
      onScroll();
    }
    history.replaceState(null, '', url(m, m === 'slides' ? slides[slide].id : (m === 'article' && anchor ? anchor.id : '')));
  }
  function setMode(m, anchor) {
    if (!MODES.includes(m) || m === mode) return;
    anchor = anchor || (mode === 'article' ? nearestBlock() : mode === 'slides' ? slides[slide] : null);
    if (document.fullscreenElement && m === 'article') document.exitFullscreen();
    // Shared sections keep one transition name each, so the browser morphs every
    // section from its place in the old view to its place in the new one.
    if (document.startViewTransition && !reduced) {
      // Only sections that are on screen in both views travel as cards. The rest fade with the page.
      const shown = (view, current) => blocks.filter(b => view === 'slides' ? b === current
        : view === 'poster' ? b.hasAttribute('data-area') : true);
      const targetSlide = slides.includes(anchor) ? anchor : slides[0];
      const before = shown(mode, slides[slide]);
      const after = shown(m, targetSlide);
      const titleOf = b => b.querySelector('h1, h2');
      const sameWording = b => b.classList.contains('hero') || (mode !== 'poster' && m !== 'poster');
      const name = on => blocks.forEach(b => {
        const travels = on && before.includes(b) && after.includes(b);
        const title = titleOf(b);
        b.style.viewTransitionName = travels ? `block-${b.id}` : '';
        b.style.viewTransitionClass = travels ? 'card' : '';
        if (title) { title.style.viewTransitionName = travels ? `title-${b.id}` : ''; title.style.viewTransitionClass = travels ? (sameWording(b) ? 'title' : 'title-swap') : ''; }
      });
      name(true);
      if (mode === 'poster' && m === 'slides') root.dataset.vt = 'grow';
      else if (mode === 'slides' && m === 'poster') root.dataset.vt = 'shrink';
      const t = document.startViewTransition(() => apply(m, anchor));
      t.ready.catch(() => {}); // an interrupted animation (window resized) still ends in the new view
      t.finished.catch(() => {}).finally(() => { name(false); delete root.dataset.vt; });
    } else apply(m, anchor);
  }
  $$('[data-set-mode]').forEach(b => b.addEventListener('click', () => setMode(b.dataset.setMode)));

  // In the poster, a click on a panel opens that panel's slide.
  let posterHintShown = false;
  main.addEventListener('click', e => {
    if (mode !== 'poster' || e.target.closest('a, button, input, summary')) return;
    if (String(getSelection()).trim()) return; // the reader is selecting text
    const block = e.target.closest('.block');
    if (block && slides.includes(block)) setMode('slides', block);
  });
  main.addEventListener('keydown', e => {
    if (mode === 'poster' && (e.key === 'Enter' || e.key === ' ') && e.target.classList.contains('block')) { e.preventDefault(); setMode('slides', e.target); }
  });

  // ---------------------------------------------------------------- export, download, share, full screen, zoom
  const pageRule = document.createElement('style');
  document.head.append(pageRule);
  function setPageRule() {
    pageRule.textContent = mode === 'slides' ? '@page { size: 1280px 720px; margin: 0; }'
      : mode === 'poster' ? '@page { size: 48in 24in; margin: 0; }' : '@page { size: A4; margin: 16mm 14mm; }';
  }
  addEventListener('beforeprint', setPageRule);
  setPageRule();
  $('#export').addEventListener('click', () => {
    setPageRule();
    toast(mode === 'poster' ? 'Choose “Save as PDF”. The page is 48 × 24 in.' : 'Choose “Save as PDF” in the print dialog.');
    setTimeout(() => print(), 350);
  });
  $('#share').addEventListener('click', async () => {
    const link = url(mode, mode === 'slides' ? slides[slide].id : '');
    const data = {title: document.title, text: 'ERIG: Entropy-Regularized Integrated Gradients for Stable Feature Attribution (WACV 2027)', url: link};
    try {
      if (navigator.share) { await navigator.share(data); return; }
      await navigator.clipboard.writeText(link);
      toast('Link to this view copied');
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      prompt('Copy this link', link);
    }
  });
  // Present: full screen with the top bar hidden. Esc leaves it.
  $('#present').addEventListener('click', () => {
    if (document.fullscreenElement) { document.exitFullscreen(); return; }
    const enter = document.documentElement.requestFullscreen?.();
    if (!enter) { toast('Full screen is not available here'); return; }
    enter.then(() => { root.classList.add('presenting'); fit(); toast('Press Esc to leave'); })
      .catch(() => toast('Full screen is not available here'));
  });
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement) root.classList.remove('presenting');
    fit();
  });

  // ---------------------------------------------------------------- keyboard
  addEventListener('keydown', e => {
    if (e.target.closest('input, textarea, select, [contenteditable], dialog') || document.querySelector('dialog[open]') || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'a') setMode('article');
    else if (k === 's') setMode('slides');
    else if (k === 'p') setMode('poster');
    else if (mode === 'slides') {
      if (['arrowright', 'pagedown', ' '].includes(k)) { e.preventDefault(); showSlide(slide + 1); }
      else if (['arrowleft', 'pageup'].includes(k)) { e.preventDefault(); showSlide(slide - 1); }
      else if (k === 'home') showSlide(0);
      else if (k === 'end') showSlide(slides.length - 1);
      else if (k === 'f') $('#present').click();
      else if (k === 'escape' && !document.fullscreenElement) setMode('article');
    } else if (mode === 'poster') {
      if (k === 'f') $('#present').click();
      else if (k === 'escape' && !document.fullscreenElement) setMode('article');
    }
  });

  // ---------------------------------------------------------------- temperature demo
  const tau = $('#tau');
  if (tau) {
    const tauNum = $('#tau-num');
    const g = [0.15, 0.4, 0.9, 1.8, 2.2, 1.2, 0.6, 0.25];
    const bars = g.map((_, i) => { const b = document.createElement('i'); b.dataset.g = `g${i + 1}`; if (i === 4) b.className = 'top'; $('#demo-bars').append(b); return b; });
    const update = () => {
      const t = 10 ** Number(tau.value);
      const z = g.map(v => v * v / t), m = Math.max(...z);
      const e = z.map(v => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
      const w = e.map(v => v / sum);
      w.forEach((v, i) => { bars[i].style.height = `${v * 100}%`; });
      if (document.activeElement !== tauNum) tauNum.value = t.toFixed(2);
      $('#demo-sum').textContent = `Largest weight ${(Math.max(...w) * 100).toFixed(1)}%. Uniform weights would be 12.5% each.`;
    };
    tau.addEventListener('input', update);
    // The temperature can also be typed. It is clamped to the range of the slider.
    const setTau = () => {
      const v = Number(tauNum.value);
      if (Number.isFinite(v) && v > 0) tau.value = String(Math.log10(Math.min(31.62, Math.max(0.1, v))));
      tauNum.blur();
      update();
    };
    tauNum.addEventListener('change', setTau);
    tauNum.addEventListener('keydown', e => { if (e.key === 'Enter') setTau(); });
    update();
  }

  // ---------------------------------------------------------------- citation box
  const citeDialog = $('#cite-dialog');
  if (citeDialog) {
    const T = 'Entropy-Regularized Integrated Gradients for Stable Feature Attribution';
    const V = 'Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision';
    const A = ['Myana, Rukmangadh Sai', 'Jha, Sumit Kumar', 'Wu, Yanzhao'];
    const EXPORTS = {
      bib: {name: 'BibTeX', file: 'erig.bib', text: $('#bibtex').textContent.trim() + '\n'},
      enw: {name: 'EndNote', file: 'erig.enw', text: ['%0 Conference Proceedings', `%T ${T}`, ...A.map(a => `%A ${a}`), `%B ${V}`, '%D 2027', '%U https://arxiv.org/abs/2611.23600'].join('\n') + '\n'},
      ris: {name: 'RefMan (RIS)', file: 'erig.ris', text: ['TY  - CONF', `T1  - ${T}`, ...A.map(a => `A1  - ${a}`), `T2  - ${V}`, 'Y1  - 2027', 'UR  - https://arxiv.org/abs/2611.23600', 'ER  - '].join('\n') + '\n'},
      refworks: {name: 'RefWorks', file: 'erig-refworks.txt', text: ['RT Conference Proceedings', 'SR Electronic(1)', ...A.map(a => `A1 ${a}`), `T1 ${T}`, `JF ${V}`, 'YR 2027', 'UL https://arxiv.org/abs/2611.23600'].join('\n') + '\n'},
    };
    let current = null;
    const showExport = key => {
      current = EXPORTS[key];
      $('#cite-raw').textContent = current.text;
      $('#cite-raw-name').textContent = current.name;
      $('#cite-raw-wrap').hidden = false;
      $$('[data-export]', citeDialog).forEach(b => b.setAttribute('aria-pressed', String(b.dataset.export === key)));
    };
    $$('[data-export]', citeDialog).forEach(b => b.addEventListener('click', () => showExport(b.dataset.export)));
    $('#cite-download').addEventListener('click', () => {
      if (!current) return;
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob([current.text], {type: 'text/plain'}));
      link.download = current.file;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    });
    $$('[data-open-cite]').forEach(b => b.addEventListener('click', () => {
      if (citeDialog.showModal) citeDialog.showModal(); else citeDialog.setAttribute('open', '');
    }));
    $('#cite-close').addEventListener('click', () => citeDialog.close());
    citeDialog.addEventListener('click', e => { if (e.target === citeDialog) citeDialog.close(); }); // click on the backdrop
  }

  // ---------------------------------------------------------------- copy buttons
  $$('[data-copy]').forEach(button => button.addEventListener('click', async () => {
    const text = document.getElementById(button.dataset.copy).textContent;
    const label = button.textContent;
    try { await navigator.clipboard.writeText(text); button.textContent = 'Copied'; }
    catch { button.textContent = 'Select and copy'; }
    setTimeout(() => { button.textContent = label; }, 2000);
  }));

  addEventListener('hashchange', () => {
    const target = location.hash ? document.getElementById(location.hash.slice(1)) : null;
    if (mode === 'slides' && slides.includes(target)) showSlide(slides.indexOf(target));
  });

  // ---------------------------------------------------------------- start in the view named by the link
  const wanted = new URLSearchParams(location.search).get('view');
  const hashed = location.hash ? document.getElementById(location.hash.slice(1)) : null;
  if (MODES.includes(wanted) && wanted !== 'article') apply(wanted, hashed);
  else { fit(); onScroll(); }
})();
