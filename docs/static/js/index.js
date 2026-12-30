/**
 * JointRF-AAV — Academic Project Page Interactions (Vanilla JS)
 * Handles: mobile navigation, active section indicator, benchmark JSON table
 * & confusion matrix explorer, accessible carousel + swipe, lightbox modal,
 * clipboard copy feedback, and scroll-to-top control.
 */
(() => {
  'use strict';

  /* Exact snapshot fallback (used only if fetch is blocked, e.g. file://) */
  const BENCHMARK_FALLBACK = {
    case_1_collinear_22: {
      scenario: 'Case 1: 22 Features (With Collinearity)',
      short: 'Case 1 (22)',
      k1_opt: -0.21632653061224494,
      k2_opt: 0.9769262807163681,
      Regular_RF: {
        train: { RMSE: 14.457491999732138, R2: 0.7497739289039453, Accuracy: 0.9781021897810219, Macro_F1: 0.9764737005913476, Confusion_Matrix: [[67, 1, 0], [1, 36, 1], [0, 0, 31]] },
        val:   { RMSE: 20.751520714378554, R2: 0.30844975196271496, Accuracy: 0.6551724137931034, Macro_F1: 0.5468975468975469, Confusion_Matrix: [[14, 0, 0], [3, 3, 4], [2, 1, 2]] },
        test:  { RMSE: 18.150045121863105, R2: 0.18885221545861153, Accuracy: 0.7666666666666667, Macro_F1: 0.6832579185520363, Confusion_Matrix: [[15, 0, 0], [0, 5, 4], [0, 3, 3]] }
      },
      Version_3: {
        train: { RMSE: 17.552831836962607, R2: 0.6311574465713412, Accuracy: 0.8905109489051095, Macro_F1: 0.8682001614205004, Confusion_Matrix: [[67, 1, 0], [5, 30, 3], [0, 6, 25]] },
        val:   { RMSE: 21.63734360966239,  R2: 0.24814902231588432, Accuracy: 0.7241379310344828, Macro_F1: 0.6551226551226551, Confusion_Matrix: [[14, 0, 0], [3, 4, 3], [2, 0, 3]] },
        test:  { RMSE: 16.72717447837122,  R2: 0.3110467673906624, Accuracy: 0.7666666666666667, Macro_F1: 0.6934523809523809, Confusion_Matrix: [[15, 0, 0], [1, 4, 4], [1, 1, 4]] }
      }
    },
    case_2_cleansed_16: {
      scenario: 'Case 2: 16 Features (Without Collinearity)',
      short: 'Case 2 (16)',
      k1_opt: -0.3387755102040817,
      k2_opt: 0.8354019158683881,
      Regular_RF: {
        train: { RMSE: 14.70803144605146,  R2: 0.7410262562243006, Accuracy: 0.9635036496350365, Macro_F1: 0.9594530130320301, Confusion_Matrix: [[67, 1, 0], [2, 34, 2], [0, 0, 31]] },
        val:   { RMSE: 20.243435739976842, R2: 0.3418993317391551, Accuracy: 0.6551724137931034, Macro_F1: 0.5468975468975469, Confusion_Matrix: [[14, 0, 0], [3, 3, 4], [2, 1, 2]] },
        test:  { RMSE: 18.62181686509546,  R2: 0.14613606427203663, Accuracy: 0.7,                Macro_F1: 0.6215589684149522, Confusion_Matrix: [[14, 1, 0], [0, 4, 5], [0, 3, 3]] }
      },
      Version_3: {
        train: { RMSE: 18.11476933147747,  R2: 0.607163120956145,  Accuracy: 0.8540145985401459, Macro_F1: 0.8151747325267474, Confusion_Matrix: [[66, 2, 0], [3, 22, 13], [0, 2, 29]] },
        val:   { RMSE: 20.95715282525515,  R2: 0.2946763507992374, Accuracy: 0.7586206896551724, Macro_F1: 0.6912267839687195, Confusion_Matrix: [[14, 0, 0], [2, 5, 3], [1, 1, 3]] },
        test:  { RMSE: 16.769165561831713, R2: 0.3075833964759206, Accuracy: 0.7333333333333333, Macro_F1: 0.6441239316239317, Confusion_Matrix: [[15, 0, 0], [1, 3, 5], [1, 1, 4]] }
      }
    }
  };

  /* ------------------------------------------------------------------------
     1. Mobile Navigation & Active Section Highlighting
     ------------------------------------------------------------------------ */
  const initNavigation = () => {
    const toggle = document.getElementById('nav-toggle');
    const linksList = document.getElementById('nav-links');
    if (!toggle || !linksList) return;

    const closeMenu = () => {
      linksList.classList.remove('is-open');
      toggle.setAttribute('aria-expanded', 'false');
    };

    toggle.addEventListener('click', () => {
      const open = linksList.classList.toggle('is-open');
      toggle.setAttribute('aria-expanded', String(open));
    });

    linksList.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', closeMenu);
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && linksList.classList.contains('is-open')) {
        closeMenu();
        toggle.focus();
      }
    });

    const navAnchors = Array.from(linksList.querySelectorAll('a[href^="#"]'));
    const sections = navAnchors
      .map((a) => document.querySelector(a.getAttribute('href')))
      .filter(Boolean);

    if ('IntersectionObserver' in window && sections.length) {
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            const id = `#${entry.target.id}`;
            navAnchors.forEach((a) => {
              a.classList.toggle('is-active', a.getAttribute('href') === id);
            });
          });
        },
        { rootMargin: '-25% 0px -65% 0px', threshold: 0 }
      );
      sections.forEach((sec) => observer.observe(sec));
    }
  };

  /* ------------------------------------------------------------------------
     2. Interactive Benchmark Results & Confusion Matrices
     ------------------------------------------------------------------------ */
  const initResultsExplorer = async () => {
    const tbody = document.getElementById('benchmark-tbody');
    const tableTitle = document.getElementById('benchmark-table-title');
    const tableMeta = document.getElementById('benchmark-table-meta');
    const cmGrid = document.getElementById('cm-grid');
    const cmSubtitle = document.getElementById('cm-subtitle');
    if (!tbody || !cmGrid) return;

    let data = BENCHMARK_FALLBACK;
    try {
      const res = await fetch('static/data/benchmark_results.json');
      if (res.ok) {
        const fetched = await res.json();
        if (fetched.case_1_collinear_22 && fetched.case_2_cleansed_16) {
          data = fetched;
        }
      }
    } catch (_) {
      /* Fallback snapshot already loaded */
    }

    const SCENARIO_SHORT = {
      case_1_collinear_22: 'Case 1 (22)',
      case_2_cleansed_16: 'Case 2 (16)'
    };
    const SPLIT_LABELS = {
      train: 'TRAIN',
      val: 'VAL',
      test: 'TEST'
    };
    const CLASS_LABELS = ['0: Remission', '1: Moderate', '2: Severe'];

    let activeScenario = 'case_2_cleansed_16';
    let activeSplit = 'all';

    const pctDelta = (regRmse, jointRmse) => ((regRmse - jointRmse) / regRmse) * 100;
    const fmt = (val, digits = 2) => Number(val).toFixed(digits);
    const fmtPct = (val) => `${(val * 100).toFixed(2)}%`;

    const renderTable = () => {
      const scenarios =
        activeScenario === 'both'
          ? ['case_1_collinear_22', 'case_2_cleansed_16']
          : [activeScenario];
      const splits = activeSplit === 'all' ? ['train', 'val', 'test'] : [activeSplit];

      if (activeScenario === 'both') {
        tableTitle.textContent = 'Both Feature Scenarios: Case 1 (22) vs. Case 2 (16 Pruned)';
        tableMeta.textContent = 'Regular RF vs. Constrained Joint RF (JointRF-AAV)';
      } else {
        const sc = data[activeScenario];
        tableTitle.textContent = sc.scenario;
        tableMeta.textContent = `Calibrated cutpoints: κ₁* = ${sc.k1_opt.toFixed(3)}, κ₂* = ${sc.k2_opt.toFixed(3)}`;
      }

      const rows = [];
      scenarios.forEach((scKey) => {
        const sc = data[scKey];
        splits.forEach((sp) => {
          const r = sc.Regular_RF[sp];
          const j = sc.Version_3[sp];
          const delta = pctDelta(r.RMSE, j.RMSE);
          const deltaDigits = sp === 'test' ? 2 : 1;
          const deltaStr = `${delta >= 0 ? '+' : ''}${delta.toFixed(deltaDigits)}%`;
          const isTest = sp === 'test';
          const jRmseBetter = j.RMSE <= r.RMSE;
          const jR2Better = j.R2 >= r.R2;
          const jAccBetter = j.Accuracy >= r.Accuracy;
          const jF1Better = j.Macro_F1 >= r.Macro_F1;

          rows.push(`
            <tr class="${isTest ? 'is-highlight-row' : ''}">
              <td>${SCENARIO_SHORT[scKey]}</td>
              <td><span class="split-pill ${isTest ? 'is-test' : ''}">${SPLIT_LABELS[sp]}</span></td>
              <td class="num">${fmt(r.RMSE, 2)}</td>
              <td class="num">${jRmseBetter ? `<strong>${fmt(j.RMSE, 2)}</strong>` : fmt(j.RMSE, 2)}</td>
              <td class="num"><span class="delta-badge ${delta >= 0 ? 'is-pos' : 'is-neg'}">${deltaStr}</span></td>
              <td class="num">${fmt(r.R2, 3)}</td>
              <td class="num">${jR2Better ? `<strong>${fmt(j.R2, 3)}</strong>` : fmt(j.R2, 3)}</td>
              <td class="num">${fmtPct(r.Accuracy)}</td>
              <td class="num">${jAccBetter ? `<strong>${fmtPct(j.Accuracy)}</strong>` : fmtPct(j.Accuracy)}</td>
              <td class="num">${fmt(r.Macro_F1, 3)}</td>
              <td class="num">${jF1Better ? `<strong>${fmt(j.Macro_F1, 3)}</strong>` : fmt(j.Macro_F1, 3)}</td>
            </tr>
          `);
        });
      });

      tbody.innerHTML = rows.join('');
    };

    const buildMatrixCard = (title, metrics, isJoint) => {
      const mat = metrics.Confusion_Matrix;
      const bodyRows = mat
        .map((row, rIdx) => {
          const rowSum = row.reduce((acc, v) => acc + v, 0) || 1;
          const cells = row
            .map((val) => {
              const ratio = val / rowSum;
              const bg = isJoint
                ? `rgba(12, 79, 74, ${(0.06 + ratio * 0.86).toFixed(2)})`
                : `rgba(30, 58, 95, ${(0.06 + ratio * 0.86).toFixed(2)})`;
              const fg = ratio >= 0.56 ? '#ffffff' : '#0f172a';
              return `<td class="cm-cell" style="background:${bg};color:${fg}">${val}<span>${Math.round(ratio * 100)}%</span></td>`;
            })
            .join('');
          return `<tr><th class="row-head" scope="row">${CLASS_LABELS[rIdx]}</th>${cells}</tr>`;
        })
        .join('');

      return `
        <div class="cm-card ${isJoint ? 'is-joint' : ''}">
          <div class="cm-card-head">
            <span class="cm-card-title">${title}</span>
            <span class="cm-card-metrics">Acc: ${fmtPct(metrics.Accuracy)} · F1: ${fmt(metrics.Macro_F1, 3)}</span>
          </div>
          <div class="table-scroll">
            <table class="cm-table">
              <thead>
                <tr>
                  <th aria-label="True versus Predicted"></th>
                  <th scope="col">Pred 0</th>
                  <th scope="col">Pred 1</th>
                  <th scope="col">Pred 2</th>
                </tr>
              </thead>
              <tbody>${bodyRows}</tbody>
            </table>
          </div>
          <p class="cm-axis-note">Rows: True BVAS class · Percentages: row recall</p>
        </div>
      `;
    };

    const renderMatrices = () => {
      const scKey = activeScenario === 'both' ? 'case_2_cleansed_16' : activeScenario;
      const spKey = activeSplit === 'all' ? 'test' : activeSplit;
      const splitCount = spKey === 'train' ? 137 : spKey === 'val' ? 29 : 30;
      const sc = data[scKey];

      cmSubtitle.textContent = `${SCENARIO_SHORT[scKey]} · ${SPLIT_LABELS[spKey]} Split (N = ${splitCount})`;
      cmGrid.innerHTML =
        buildMatrixCard('Regular RF (Independent)', sc.Regular_RF[spKey], false) +
        buildMatrixCard('JointRF-AAV (Constrained)', sc.Version_3[spKey], true);
    };

    const bindGroup = (selector, onChange) => {
      const buttons = Array.from(document.querySelectorAll(selector));
      buttons.forEach((btn) => {
        btn.addEventListener('click', () => {
          buttons.forEach((b) => {
            const active = b === btn;
            b.classList.toggle('is-active', active);
            b.setAttribute('aria-selected', String(active));
          });
          onChange(btn);
          renderTable();
          renderMatrices();
        });
      });
    };

    bindGroup('[data-scenario]', (btn) => {
      activeScenario = btn.dataset.scenario;
    });
    bindGroup('[data-split]', (btn) => {
      activeSplit = btn.dataset.split;
    });

    renderTable();
    renderMatrices();
  };

  /* ------------------------------------------------------------------------
     3. Accessible Figures Carousel with Touch Swipe
     ------------------------------------------------------------------------ */
  const initCarousel = () => {
    const wrapper = document.getElementById('figures-carousel');
    const track = document.getElementById('carousel-track');
    const dotsWrap = document.getElementById('carousel-dots');
    const counter = document.getElementById('carousel-counter');
    const prevBtn = document.getElementById('carousel-prev');
    const nextBtn = document.getElementById('carousel-next');
    const thumbs = Array.from(document.querySelectorAll('.thumb-btn'));
    if (!wrapper || !track) return;

    const slides = Array.from(track.querySelectorAll('.carousel-slide'));
    const total = slides.length;
    let index = 0;

    if (dotsWrap) {
      dotsWrap.innerHTML = slides
        .map(
          (_, i) =>
            `<button type="button" class="carousel-dot${i === 0 ? ' is-active' : ''}" role="tab" aria-selected="${i === 0}" aria-label="Show figure ${i + 1}" data-dot="${i}"></button>`
        )
        .join('');
    }
    const dots = dotsWrap ? Array.from(dotsWrap.querySelectorAll('.carousel-dot')) : [];

    const goTo = (nextIdx) => {
      index = ((nextIdx % total) + total) % total;
      track.style.transform = `translateX(-${index * 100}%)`;
      if (counter) counter.textContent = `${index + 1} / ${total}`;
      dots.forEach((d, i) => {
        const active = i === index;
        d.classList.toggle('is-active', active);
        d.setAttribute('aria-selected', String(active));
      });
      thumbs.forEach((t, i) => {
        t.classList.toggle('is-active', i === index);
      });
    };

    prevBtn?.addEventListener('click', () => goTo(index - 1));
    nextBtn?.addEventListener('click', () => goTo(index + 1));
    dots.forEach((d) => d.addEventListener('click', () => goTo(Number(d.dataset.dot))));
    thumbs.forEach((t) => t.addEventListener('click', () => goTo(Number(t.dataset.slide))));

    wrapper.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') goTo(index - 1);
      if (e.key === 'ArrowRight') goTo(index + 1);
    });

    /* Touch swipe support */
    let startX = null;
    track.addEventListener(
      'touchstart',
      (e) => {
        if (e.touches.length === 1) startX = e.touches[0].clientX;
      },
      { passive: true }
    );
    track.addEventListener(
      'touchend',
      (e) => {
        if (startX === null || !e.changedTouches.length) return;
        const dx = e.changedTouches[0].clientX - startX;
        if (Math.abs(dx) > 48) goTo(dx < 0 ? index + 1 : index - 1);
        startX = null;
      },
      { passive: true }
    );
  };

  /* ------------------------------------------------------------------------
     4. Lightbox Modal Viewer
     ------------------------------------------------------------------------ */
  const initLightbox = () => {
    const lightbox = document.getElementById('lightbox');
    const img = document.getElementById('lightbox-img');
    const caption = document.getElementById('lightbox-caption');
    const closeBtn = document.getElementById('lightbox-close');
    if (!lightbox || !img || !caption) return;

    let lastFocused = null;

    const open = (src, alt, text) => {
      lastFocused = document.activeElement;
      img.src = src;
      img.alt = alt || '';
      caption.textContent = text || '';
      lightbox.hidden = false;
      document.body.style.overflow = 'hidden';
      closeBtn?.focus();
    };

    const close = () => {
      if (lightbox.hidden) return;
      lightbox.hidden = true;
      img.src = '';
      document.body.style.overflow = '';
      if (lastFocused && typeof lastFocused.focus === 'function') lastFocused.focus();
    };

    document.querySelectorAll('[data-lightbox-src]').forEach((trigger) => {
      trigger.addEventListener('click', () => {
        const innerImg = trigger.querySelector('img');
        open(
          trigger.dataset.lightboxSrc,
          innerImg ? innerImg.alt : '',
          trigger.dataset.lightboxCaption || ''
        );
      });
    });

    lightbox.querySelectorAll('[data-lightbox-close]').forEach((el) => {
      el.addEventListener('click', close);
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !lightbox.hidden) close();
    });
  };

  /* ------------------------------------------------------------------------
     5. Clipboard Copy Buttons (BibTeX & Python Snippet)
     ------------------------------------------------------------------------ */
  const initCopyButtons = () => {
    document.querySelectorAll('[data-copy-target]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const target = document.getElementById(btn.dataset.copyTarget);
        const label = btn.querySelector('span');
        if (!target) return;
        const text = target.innerText.trim();

        let copied = false;
        if (navigator.clipboard && window.isSecureContext) {
          try {
            await navigator.clipboard.writeText(text);
            copied = true;
          } catch (_) {
            copied = false;
          }
        }
        if (!copied) {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          try {
            copied = document.execCommand('copy');
          } catch (_) {
            copied = false;
          }
          document.body.removeChild(ta);
        }

        if (copied && label) {
          const orig = label.textContent;
          label.textContent = 'Copied!';
          btn.classList.add('is-copied');
          setTimeout(() => {
            label.textContent = orig;
            btn.classList.remove('is-copied');
          }, 1800);
        }
      });
    });
  };

  /* ------------------------------------------------------------------------
     6. Floating Scroll-to-Top Button
     ------------------------------------------------------------------------ */
  const initScrollTop = () => {
    const btn = document.getElementById('scroll-top-btn');
    if (!btn) return;
    const sync = () => {
      btn.hidden = window.scrollY < 420;
    };
    window.addEventListener('scroll', sync, { passive: true });
    btn.addEventListener('click', () => {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
    sync();
  };

  document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initResultsExplorer();
    initCarousel();
    initLightbox();
    initCopyButtons();
    initScrollTop();
  });
})();
