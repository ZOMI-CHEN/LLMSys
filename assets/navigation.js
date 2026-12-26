const llmsysSearchIndex = new URL("../search.json", document.currentScript.src);

// Keep caption anchors in the current page, including in local previews.
for (const link of document.querySelectorAll('figcaption a[href^="#"]')) {
  link.classList.add("no-external");
}

document.addEventListener("DOMContentLoaded", () => {
  const lightbox = window.lightboxQuarto;
  const lightboxWrappers = document.querySelectorAll(".quarto-float.lightbox:not(a)");
  if (lightbox && lightboxWrappers.length) {
    // Quarto can mark both the figure wrapper and its image link as lightbox triggers.
    // Unbind the wrapper so clicks on caption links keep their normal navigation.
    lightbox.destroy();
    for (const wrapper of lightboxWrappers) wrapper.classList.remove("lightbox");
    lightbox.reload();
  }

  if (lightbox && document.body.classList.contains("llmsys-image-preview")) {
    // GLightbox disables outside clicks on mobile, including taps on the backdrop.
    document.addEventListener("click", event => {
      if (event.target.closest(".glightbox-mobile .glightbox-container") &&
          !event.target.closest(".gslide-media, .gslide-description, .gbtn")) {
        lightbox.close();
      }
    });
  }

  const tocTitle = document.querySelector("#TOC > #toc-title");
  const outline = document.querySelector("#TOC > ul");
  if (tocTitle && outline?.querySelector(":scope > li > ul .nav-link")) {
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.textContent = tocTitle.textContent;
    outline.id ||= "llmsys-outline";
    toggle.setAttribute("aria-controls", outline.id);
    function setExpanded(expanded) {
      toggle.setAttribute("aria-expanded", String(expanded));
      toggle.title = expanded ? "仅显示二级标题" : "展开全部标题";
    }
    setExpanded(true);
    toggle.addEventListener("click", () => setExpanded(toggle.getAttribute("aria-expanded") !== "true"));
    tocTitle.replaceChildren(toggle);
  }

  for (const section of document.querySelectorAll("#quarto-document-content section.level2")) {
    const heading = section.querySelector(":scope > h2");
    if (!heading || heading.textContent.replace(/^\s*[\d.]+\s+/, "").trim() !== "本节视频") continue;
    for (const frame of section.querySelectorAll(":scope > iframe, :scope > p > iframe")) {
      const player = new URL(frame.getAttribute("src"), document.baseURI);
      if (!["http:", "https:"].includes(player.protocol) || player.origin === location.origin) continue;
      const block = frame.parentElement.matches("p") && frame.parentElement.children.length === 1
        ? frame.parentElement : frame;
      const previous = block.previousElementSibling;
      const grid = previous?.classList.contains("llmsys-video-grid") ? previous : document.createElement("div");
      if (!grid.isConnected) {
        grid.className = "llmsys-video-grid";
        block.before(grid);
      }
      const card = document.createElement("div");
      card.className = "llmsys-video-card";
      grid.append(card);
      const label = frame.title || `本节视频 ${grid.children.length}`;
      frame.title = label;
      frame.loading = "lazy";
      if (player.hostname === "player.bilibili.com") player.searchParams.set("autoplay", "0");
      const poster = frame.dataset.poster;
      if (poster) {
        const button = document.createElement("button");
        button.type = "button";
        button.setAttribute("aria-label", `播放 ${label}`);
        const cover = document.createElement("img");
        cover.src = poster;
        cover.alt = "";
        cover.loading = "lazy";
        const play = document.createElement("span");
        play.className = "bi bi-play-fill";
        play.setAttribute("aria-hidden", "true");
        button.append(cover, play);
        card.append(button);
        button.addEventListener("click", () => {
          player.searchParams.set("autoplay", "1");
          frame.src = player.href;
          frame.loading = "eager";
          button.replaceWith(frame);
          frame.focus();
        }, { once: true });
      } else {
        frame.src = player.href;
        card.append(frame);
      }
      if (block !== frame || poster) block.remove();
    }
  }

  const sidebar = document.querySelector("#quarto-sidebar");
  if (!sidebar) return;

  const activeLink = sidebar.querySelector("a.sidebar-item-text.active");
  activeLink?.setAttribute("aria-current", "page");
  function revealActiveLink() {
    if (!activeLink?.getClientRects().length) return;
    const link = activeLink.getBoundingClientRect();
    const viewport = sidebar.getBoundingClientRect();
    if (link.bottom > viewport.bottom) {
      sidebar.scrollTop += link.bottom - viewport.bottom + 12;
    } else if (link.top < viewport.top) {
      sidebar.scrollTop += link.top - viewport.top - 12;
    }
  }

  window.addEventListener("pageshow", () => requestAnimationFrame(revealActiveLink));
  sidebar.addEventListener("shown.bs.collapse", event => {
    if (event.target === sidebar) revealActiveLink();
  });

  const overviewRow = Array.from(sidebar.querySelectorAll(
    ".sidebar-menu-container > ul > li > .sidebar-item-container"
  )).find(row => row.querySelector(".menu-text")?.textContent.trim() === "概述：大模型系统");
  const overviewToggle = overviewRow?.querySelector(".sidebar-item-toggle");
  const overview = overviewToggle && document.getElementById(overviewToggle.getAttribute("aria-controls"));
  if (overview && !overviewRow.contains(activeLink) && !overview.contains(activeLink)) {
    overview.classList.remove("show");
    overviewToggle.classList.add("collapsed");
    overviewToggle.setAttribute("aria-expanded", "false");
  }

  for (const label of sidebar.querySelectorAll(
    ".sidebar-section.depth1 > .sidebar-item-section > .sidebar-item-container .menu-text"
  )) {
    const text = label.firstChild;
    const chapter = text?.nodeType === Node.TEXT_NODE && text.data.match(/^(第\d+章)\s+/u);
    if (!chapter) continue;
    const number = document.createElement("span");
    number.className = "llmsys-chapter-number";
    number.textContent = chapter[1];
    text.replaceWith(number, " " + text.data.slice(chapter[0].length));
  }

  for (const link of sidebar.querySelectorAll(".sidebar-item:not(.sidebar-item-section) a.sidebar-item-text")) {
    const suffix = link.querySelector(".menu-text")?.lastChild;
    const hasDoneSuffix = suffix?.nodeType === Node.TEXT_NODE && /\s+\(DONE\)\s*$/u.test(suffix.data);
    const done = hasDoneSuffix || Boolean(link.querySelector(".llmsys-section-done"));
    link.classList.toggle("llmsys-draft-link", !done);
    if (!done) continue;

    if (hasDoneSuffix) suffix.data = suffix.data.replace(/\s+\(DONE\)\s*$/u, "");
    const status = document.createElement("span");
    status.className = "llmsys-completion";
    status.title = "已完成";
    const check = document.createElement("span");
    check.setAttribute("aria-hidden", "true");
    check.textContent = "✓";
    const statusText = document.createElement("span");
    statusText.className = "visually-hidden";
    statusText.textContent = "，已完成";
    status.append(check, statusText);
    link.append(status);
  }

  function expandChapterGroups(chapter) {
    for (const group of chapter.querySelectorAll(".sidebar-section.depth3.collapse")) {
      group.classList.add("show");
      const toggle = group.parentElement.querySelector(":scope > .sidebar-item-container .sidebar-item-toggle");
      if (toggle) {
        toggle.classList.remove("collapsed");
        toggle.setAttribute("aria-expanded", "true");
      }
    }
  }

  const chapters = sidebar.querySelectorAll(".sidebar-section.depth2.collapse");
  const chapterObserver = new MutationObserver(changes => {
    for (const { target: chapter } of changes) {
      if (chapter.classList.contains("show")) expandChapterGroups(chapter);
    }
  });

  for (const chapter of chapters) {
    if (chapter.classList.contains("show")) expandChapterGroups(chapter);
    chapterObserver.observe(chapter, { attributes: true, attributeFilter: ["class"] });
  }

  sidebar.addEventListener("click", event => {
    const toggle = event.target.closest(".sidebar-item-toggle[aria-controls]");
    if (!toggle || toggle.getAttribute("aria-expanded") === "true") return;
    const chapter = document.getElementById(toggle.getAttribute("aria-controls"));
    if (chapter?.matches(".sidebar-section.depth2")) expandChapterGroups(chapter);
  }, true);

  const title = document.querySelector("#title-block-header");
  const navbar = document.querySelector("#quarto-header .navbar-container");
  if (!title || !navbar) return;

  for (const credit of document.querySelectorAll("#quarto-document-content .source-credit")) {
    const icon = document.createElement("i");
    icon.className = "bi bi-person-fill";
    icon.setAttribute("aria-hidden", "true");
    credit.prepend(icon);
  }

  function iconButton(className, iconName, label) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = className;
    button.title = label;
    button.setAttribute("aria-label", label);
    const icon = document.createElement("i");
    icon.className = `bi bi-${iconName}`;
    icon.setAttribute("aria-hidden", "true");
    button.append(icon);
    return button;
  }

  const toggle = iconButton("llmsys-sidebar-toggle", "list", "切换全书目录");
  toggle.setAttribute("aria-controls", sidebar.id);
  const breadcrumb = title.querySelector(".quarto-title-breadcrumbs");
  if (breadcrumb) breadcrumb.prepend(toggle);
  else title.prepend(toggle);

  function setHidden(hidden) {
    document.body.classList.toggle("llmsys-sidebar-hidden", hidden);
    toggle.setAttribute("aria-expanded", String(!hidden));
    toggle.setAttribute("aria-label", hidden ? "展开全书目录" : "隐藏全书目录");
    toggle.title = toggle.getAttribute("aria-label");
    sessionStorage.setItem("llmsys-sidebar-hidden", String(hidden));
  }
  setHidden(sessionStorage.getItem("llmsys-sidebar-hidden") === "true");
  requestAnimationFrame(revealActiveLink);
  toggle.addEventListener("click", () => {
    const hidden = toggle.getAttribute("aria-expanded") === "true";
    setHidden(hidden);
    if (!hidden) revealActiveLink();
  });

  const search = iconButton("llmsys-top-search", "search", "Search");
  search.setAttribute("aria-haspopup", "dialog");
  search.setAttribute("aria-controls", "llmsys-search-dialog");
  navbar.querySelector(".quarto-navbar-tools").append(search);

  const dialog = document.createElement("dialog");
  dialog.id = "llmsys-search-dialog";
  dialog.setAttribute("aria-labelledby", "llmsys-search-label");
  dialog.innerHTML = `
    <div class="llmsys-search-header">
      <label id="llmsys-search-label" for="llmsys-search-input">Search</label>
    </div>
    <input id="llmsys-search-input" type="search" placeholder="Search the book" autocomplete="off" autofocus>
    <p class="llmsys-search-status" role="status"></p>
    <ol class="llmsys-search-results"></ol>
  `;
  const close = iconButton("llmsys-search-close", "x-lg", "Close search");
  dialog.querySelector(".llmsys-search-header").append(close);
  document.body.append(dialog);
  const input = dialog.querySelector("input");
  const status = dialog.querySelector("[role=status]");
  const results = dialog.querySelector("ol");
  let index;
  let loading;

  function showResults() {
    const terms = input.value.trim().toLowerCase().split(/\s+/u).filter(Boolean);
    results.replaceChildren();
    if (!terms.length) {
      status.textContent = "";
      return;
    }
    if (!index) {
      status.textContent = loading ? "Loading search index…" : "Search index unavailable.";
      return;
    }
    const matches = [];
    for (const entry of index) {
      if (!terms.every(term => entry.haystack.includes(term))) continue;
      const score = terms.reduce((sum, term) => sum +
        (entry.title.toLowerCase().includes(term) ? 3 : 0) +
        (entry.section.toLowerCase().includes(term) ? 2 : 0), 0);
      matches.push({ entry, score });
    }
    matches.sort((left, right) => right.score - left.score);
    const visible = matches.slice(0, 12);
    status.textContent = matches.length
      ? `Showing ${visible.length} of ${matches.length} results`
      : "No matching results.";
    for (const { entry } of visible) {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = new URL(entry.href, llmsysSearchIndex);
      link.textContent = entry.section ? `${entry.title} · ${entry.section}` : entry.title;
      const excerpt = document.createElement("small");
      const text = entry.text.trim().replace(/\s+/gu, " ");
      const start = Math.max(0, text.toLowerCase().indexOf(terms[0]) - 34);
      excerpt.textContent = (start ? "…" : "") + text.slice(start, start + 140) +
        (text.length > start + 140 ? "…" : "");
      item.append(link, excerpt);
      results.append(item);
    }
  }

  function openSearch() {
    if (!dialog.open) dialog.showModal();
    input.focus();
    if (!index && !loading) {
      loading = fetch(llmsysSearchIndex)
        .then(response => {
          if (!response.ok) throw new Error("Search index unavailable");
          return response.json();
        })
        .then(entries => {
          index = entries.map(({ href, title, section = "", text = "" }) => ({
            href, title, section, text,
            haystack: `${title} ${section} ${text}`.toLowerCase()
          }));
        })
        .catch(() => {})
        .finally(() => {
          loading = undefined;
          showResults();
        });
    }
    showResults();
  }
  search.addEventListener("click", openSearch);
  close.addEventListener("click", () => dialog.close());
  input.addEventListener("input", showResults);
  input.addEventListener("keydown", event => {
    if (event.key !== "ArrowDown") return;
    const first = results.querySelector("a");
    if (!first) return;
    event.preventDefault();
    first.focus();
  });
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) {
      dialog.close();
    }
  });
  results.addEventListener("click", event => {
    if (event.target.closest("a")) dialog.close();
  });
  window.addEventListener("keydown", (event) => {
    if (dialog.open && event.key === "Escape") {
      event.preventDefault();
      event.stopImmediatePropagation();
      dialog.close();
    } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      event.stopImmediatePropagation();
      openSearch();
    }
  }, true);

  const searchBox = sidebar.querySelector(".sidebar-search");
  if (searchBox) {
    const keys = document.createElement("span");
    keys.className = "llmsys-search-keys";
    keys.setAttribute("aria-hidden", "true");
    const modifier = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘" : "Ctrl";
    keys.innerHTML = `<kbd>${modifier}</kbd><span>+</span><kbd>K</kbd>`;
    searchBox.append(keys);
  }
});
