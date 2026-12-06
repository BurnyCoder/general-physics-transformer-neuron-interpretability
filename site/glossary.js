/**
 * Interactive Layman & Expert Jargon Tooltip Engine and Searchable Glossary Panel.
 *
 * Global context:
 *   Reads the deterministically exported `data/glossary.json` (single source of
 *   truth from `src/gphyt_interp/glossary.py`) and attaches:
 *     1. Instant dual-mode (Layman + Expert + citation) floating popovers on hover,
 *        tap, or keyboard focus for EVERY `.jt[data-term]` element across the site;
 *     2. A searchable, category-filterable side-by-side Layman & Expert Glossary
 *        section (`#glossary-panel`) covering all 56 physics, interpretability, and
 *        statistical terms.
 */

let glossaryMap = new Map();
let glossaryEntries = [];
let glossaryCategories = [];
let getExpertModeRef = () => false;
let popoverEl = null;
let pinnedTrigger = null;
let hideTimer = null;

/**
 * Wrap any term display string in an interactive jargon tooltip span.
 * Safe to call even before `glossary.json` finishes loading (event delegation resolves lazily).
 */
export function jt(key, displayHtml) {
  return `<span class="jt" data-term="${key}" tabindex="0" role="button" aria-haspopup="dialog">${displayHtml}</span>`;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function ensurePopover() {
  if (popoverEl) return popoverEl;
  popoverEl = document.createElement("div");
  popoverEl.id = "jargon-popover";
  popoverEl.className = "jargon-popover";
  popoverEl.setAttribute("role", "dialog");
  popoverEl.style.display = "none";
  popoverEl.addEventListener("pointerenter", () => {
    if (hideTimer) {
      clearTimeout(hideTimer);
      hideTimer = null;
    }
  });
  popoverEl.addEventListener("pointerleave", () => {
    if (!pinnedTrigger) scheduleHide();
  });
  document.body.appendChild(popoverEl);
  return popoverEl;
}

function scheduleHide() {
  if (hideTimer) clearTimeout(hideTimer);
  hideTimer = setTimeout(() => {
    if (!pinnedTrigger && popoverEl) {
      popoverEl.style.display = "none";
    }
  }, 140);
}

function showPopoverFor(triggerEl, pin = false) {
  const key = triggerEl.dataset.term;
  const entry = glossaryMap.get(key);
  if (!entry) return;
  if (hideTimer) {
    clearTimeout(hideTimer);
    hideTimer = null;
  }
  if (pin) pinnedTrigger = triggerEl;

  const pop = ensurePopover();
  const expertFirst = Boolean(getExpertModeRef());
  const laymanBlock = `
    <div class="jp-block ${expertFirst ? "secondary" : "primary layman"}">
      <div class="jp-lbl">Layman (Plain English)</div>
      <div class="jp-txt">${escapeHtml(entry.layman)}</div>
    </div>`;
  const expertBlock = `
    <div class="jp-block ${expertFirst ? "primary expert" : "secondary"}">
      <div class="jp-lbl">Expert (Technical Definition)</div>
      <div class="jp-txt">${escapeHtml(entry.expert)}</div>
    </div>`;
  const citeHtml = entry.citation
    ? entry.url
      ? `<div class="jp-cite">Source: <a href="${escapeHtml(entry.url)}" target="_blank" rel="noopener">${escapeHtml(entry.citation)}</a></div>`
      : `<div class="jp-cite">Source: ${escapeHtml(entry.citation)}</div>`
    : "";

  pop.innerHTML = `
    <div class="jp-head">
      <span class="jp-term">${escapeHtml(entry.term)}</span>
      <span class="jp-cat">${escapeHtml(entry.category)}</span>
    </div>
    ${expertFirst ? expertBlock + laymanBlock : laymanBlock + expertBlock}
    ${citeHtml}
  `;
  pop.style.display = "block";

  // Position cleanly inside viewport without clipping off left/right/top/bottom edges.
  const rect = triggerEl.getBoundingClientRect();
  const popW = Math.min(400, window.innerWidth - 24);
  pop.style.width = `${popW}px`;
  const popH = pop.offsetHeight || 220;

  let left = rect.left + rect.width / 2 - popW / 2;
  left = Math.max(12, Math.min(window.innerWidth - popW - 12, left));

  let top = rect.bottom + 8;
  if (top + popH > window.innerHeight - 12 && rect.top - popH - 8 > 12) {
    top = rect.top - popH - 8;
  }
  top = Math.max(12, Math.min(window.innerHeight - popH - 12, top));

  pop.style.left = `${Math.round(left + window.scrollX)}px`;
  pop.style.top = `${Math.round(top + window.scrollY)}px`;
}

function bindGlobalTooltipDelegation() {
  document.addEventListener("pointerover", (evt) => {
    const el = evt.target && evt.target.closest ? evt.target.closest(".jt[data-term]") : null;
    if (el && !pinnedTrigger) {
      showPopoverFor(el, false);
    }
  });

  document.addEventListener("pointerout", (evt) => {
    const el = evt.target && evt.target.closest ? evt.target.closest(".jt[data-term]") : null;
    if (el && !pinnedTrigger) {
      scheduleHide();
    }
  });

  document.addEventListener("focusin", (evt) => {
    const el = evt.target && evt.target.closest ? evt.target.closest(".jt[data-term]") : null;
    if (el) showPopoverFor(el, false);
  });

  document.addEventListener("click", (evt) => {
    const el = evt.target && evt.target.closest ? evt.target.closest(".jt[data-term]") : null;
    if (el) {
      evt.stopPropagation();
      if (pinnedTrigger === el && popoverEl && popoverEl.style.display === "block") {
        pinnedTrigger = null;
        popoverEl.style.display = "none";
      } else {
        showPopoverFor(el, true);
      }
      return;
    }
    if (popoverEl && !popoverEl.contains(evt.target)) {
      pinnedTrigger = null;
      popoverEl.style.display = "none";
    }
  });

  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && popoverEl) {
      pinnedTrigger = null;
      popoverEl.style.display = "none";
    }
  });
}

function renderGlossarySection(rootEl) {
  if (!rootEl) return;
  let activeCat = "ALL";
  let query = "";

  rootEl.innerHTML = `
    <div class="gloss-controls">
      <input id="gloss-search" class="gloss-search" type="search" placeholder="Search any term, symbol (e.g., ω, α, ρ, NMSE, SAE, OOD, Shapiro)..." />
      <div id="gloss-cats" class="gloss-cats"></div>
    </div>
    <div id="gloss-count" class="gloss-count"></div>
    <div id="gloss-grid" class="gloss-grid"></div>
  `;

  const catsEl = rootEl.querySelector("#gloss-cats");
  const searchEl = rootEl.querySelector("#gloss-search");
  const countEl = rootEl.querySelector("#gloss-count");
  const gridEl = rootEl.querySelector("#gloss-grid");

  const catList = ["ALL", ...glossaryCategories];
  catsEl.innerHTML = catList
    .map((c) => {
      const n = c === "ALL" ? glossaryEntries.length : glossaryEntries.filter((e) => e.category === c).length;
      return `<button class="gloss-cat-btn ${c === "ALL" ? "active" : ""}" data-cat="${escapeHtml(c)}">${c === "ALL" ? "All Terms" : escapeHtml(c)} (${n})</button>`;
    })
    .join("");

  const updateList = () => {
    const q = query.trim().toLowerCase();
    const filtered = glossaryEntries.filter((e) => {
      if (activeCat !== "ALL" && e.category !== activeCat) return false;
      if (!q) return true;
      return (
        e.term.toLowerCase().includes(q) ||
        e.key.toLowerCase().includes(q) ||
        e.layman.toLowerCase().includes(q) ||
        e.expert.toLowerCase().includes(q) ||
        e.category.toLowerCase().includes(q)
      );
    });
    countEl.textContent = `Showing ${filtered.length} of ${glossaryEntries.length} explained terms (both Layman & Expert views shown side by side)`;

    gridEl.innerHTML = filtered
      .map((e) => {
        const cite = e.citation
          ? e.url
            ? `<a class="gloss-cite" href="${escapeHtml(e.url)}" target="_blank" rel="noopener">${escapeHtml(e.citation)}</a>`
            : `<span class="gloss-cite">${escapeHtml(e.citation)}</span>`
          : "";
        return `
          <article class="gloss-card" id="term-${escapeHtml(e.key)}">
            <div class="gloss-card-hdr">
              <h4>${escapeHtml(e.term)}</h4>
              <span class="jp-cat">${escapeHtml(e.category)}</span>
            </div>
            <div class="gloss-dual">
              <div class="gloss-col layman">
                <div class="gloss-col-lbl">Layman (Plain English)</div>
                <p>${escapeHtml(e.layman)}</p>
              </div>
              <div class="gloss-col expert">
                <div class="gloss-col-lbl">Expert (Technical)</div>
                <p>${escapeHtml(e.expert)}</p>
                ${cite}
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  };

  catsEl.querySelectorAll(".gloss-cat-btn").forEach((btn) => {
    btn.onclick = () => {
      activeCat = btn.dataset.cat;
      catsEl.querySelectorAll(".gloss-cat-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateList();
    };
  });
  searchEl.oninput = () => {
    query = searchEl.value;
    updateList();
  };
  updateList();
}

export async function initGlossary(getExpertModeFn, glossarySectionEl) {
  getExpertModeRef = getExpertModeFn || (() => false);
  bindGlobalTooltipDelegation();

  try {
    const resp = await fetch("data/glossary.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const payload = await resp.json();
    glossaryEntries = payload.entries || [];
    glossaryCategories = payload.categories || [];
    glossaryMap = new Map(glossaryEntries.map((e) => [e.key, e]));
    renderGlossarySection(glossarySectionEl);
  } catch (err) {
    console.error("Failed to load data/glossary.json:", err);
  }
}

export function refreshOpenPopover() {
  if (pinnedTrigger && popoverEl && popoverEl.style.display === "block") {
    showPopoverFor(pinnedTrigger, true);
  }
}
