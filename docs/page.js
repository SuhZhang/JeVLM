"use strict";

function bindTabs(group, onSelect) {
  const tabs = Array.from(group.querySelectorAll('[role="tab"]'));
  const panels = tabs.map((tab) => document.getElementById(tab.getAttribute("aria-controls")));
  function select(index, focus = false) {
    tabs.forEach((tab, position) => {
      const active = index === position;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      panels[position].hidden = !active;
    });
    onSelect(index);
    if (focus) tabs[index].focus();
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => select(index));
    tab.addEventListener("keydown", (event) => {
      const destinations = {
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        ArrowRight: (index + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      };
      if (!(event.key in destinations)) return;
      event.preventDefault();
      select(destinations[event.key], true);
    });
  });
  group.hidden = false;
  select(0);
  return select;
}

const cases = Array.from(document.querySelectorAll(".case-page"));
const showRound = cases.map((article) => {
  const film = article.querySelector(".film");
  const addedViews = Array.from(film.querySelectorAll("[data-added]"), (figure) => {
    const image = figure.querySelector("img");
    return { image, description: image.alt, label: figure.querySelector("figcaption").firstChild.textContent.trim() };
  });
  return bindTabs(article.querySelector(".trace-controls"), (index) => {
    film.dataset.step = String(index + 1);
    for (const { image, description, label } of addedViews) {
      image.alt = index === 0 ? label + " has not yet been sent to Jet." : description;
    }
  });
});

const pager = document.querySelector(".case-pager");
const casePosition = pager.querySelector(".case-position");
const caseAnnouncement = pager.querySelector(".case-announcement");
let currentCase = 0;
function showCase(index) {
  currentCase = (index + cases.length) % cases.length;
  cases.forEach((article, position) => {
    article.hidden = position !== currentCase;
  });
  showRound[currentCase](0);
  casePosition.textContent = "Case " + (currentCase + 1) + " of " + cases.length;
  caseAnnouncement.textContent = ". " + cases[currentCase].querySelector("h3").textContent;
}
pager.querySelector(".pager-prev").addEventListener("click", () => showCase(currentCase - 1));
pager.querySelector(".pager-next").addEventListener("click", () => showCase(currentCase + 1));
pager.addEventListener("keydown", (event) => {
  const positions = { ArrowLeft: currentCase - 1, ArrowRight: currentCase + 1, Home: 0, End: cases.length - 1 };
  if (!(event.key in positions)) return;
  event.preventDefault();
  showCase(positions[event.key]);
});
showCase(0);
pager.hidden = false;

const menuButton = document.querySelector(".nav-toggle");
const nav = document.getElementById("primary-nav");
function setMenu(open) {
  menuButton.setAttribute("aria-expanded", String(open));
  nav.classList.toggle("is-open", open);
}
menuButton.addEventListener("click", () => setMenu(menuButton.getAttribute("aria-expanded") !== "true"));
nav.addEventListener("click", (event) => {
  if (event.target.closest("a")) setMenu(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && menuButton.getAttribute("aria-expanded") === "true") {
    setMenu(false);
    menuButton.focus();
  }
});
window.matchMedia("(max-width: 736px)").addEventListener("change", () => setMenu(false));

const sections = Array.from(nav.querySelectorAll('a[href^="#"]'), (link) => ({
  link,
  section: document.querySelector(link.hash),
}));
let navigationFrame = 0;
function updateSectionLink() {
  navigationFrame = 0;
  const atPageEnd = Math.ceil(window.scrollY + window.innerHeight) >= document.documentElement.scrollHeight;
  const readingLine = atPageEnd ? window.innerHeight : Math.min(200, window.innerHeight * 0.25);
  let activeLink;
  for (const { link, section } of sections) {
    if (section.getBoundingClientRect().top > readingLine) break;
    activeLink = link;
  }
  for (const { link } of sections) {
    if (link === activeLink) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
function scheduleSectionUpdate() {
  if (!navigationFrame) navigationFrame = requestAnimationFrame(updateSectionLink);
}
window.addEventListener("scroll", scheduleSectionUpdate, { passive: true });
window.addEventListener("resize", scheduleSectionUpdate);
window.addEventListener("load", scheduleSectionUpdate);
updateSectionLink();

const citation = document.getElementById("bibtex-entry");
const citationActions = document.querySelector(".citation-actions");
citationActions.hidden = false;
citationActions.querySelector("button").addEventListener("click", async () => {
  let copied;
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copied = true;
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(citation);
    try {
      copied = document.execCommand("copy");
    } catch {
      copied = false;
    }
    if (copied) selection.removeAllRanges();
  }
  citationActions.querySelector('[role="status"]').textContent = copied
    ? "Citation copied."
    : "Citation selected. Use your device’s Copy command.";
});
