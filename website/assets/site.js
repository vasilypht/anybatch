// Tabs. In docs/, blocks that belong together stand in <div class="tabs">: GitHub shows them one
// after another, and so does the site without JavaScript.
for (const [group, box] of document.querySelectorAll(".md-typeset .tabs").entries()) {
  const panels = [...box.children];
  const bar = document.createElement("div");
  bar.className = "tabs__bar";
  bar.setAttribute("role", "tablist");

  const tabs = panels.map((panel, index) => {
    const title = panel.querySelector(":scope > .filename");
    const tab = document.createElement("button");
    tab.type = "button";
    tab.id = `tab-${group}-${index}`;
    tab.textContent = panel.dataset.title ?? title?.textContent.trim() ?? `${index + 1}`;
    tab.setAttribute("role", "tab");
    title?.remove();
    panel.id ||= `panel-${group}-${index}`;
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", tab.id);
    tab.setAttribute("aria-controls", panel.id);
    bar.append(tab);
    return tab;
  });

  const select = (chosen) => {
    for (const [index, tab] of tabs.entries()) {
      tab.setAttribute("aria-selected", String(index === chosen));
      tab.tabIndex = index === chosen ? 0 : -1;
      panels[index].hidden = index !== chosen;
    }
  };
  // Whoever reads the Python of one example wants that of the others too.
  const selectEverywhere = (name) =>
    document.querySelectorAll(".tabs").forEach((other) => other.dispatchEvent(new CustomEvent("tab", { detail: name })));
  box.addEventListener("tab", ({ detail }) => {
    const index = tabs.findIndex((tab) => tab.textContent === detail);
    if (index >= 0) select(index);
  });

  bar.addEventListener("click", ({ target }) => {
    if (!tabs.includes(target)) return;
    // Tabs above may change their height; the clicked one must not move away.
    const top = target.getBoundingClientRect().top;
    selectEverywhere(target.textContent);
    window.scrollBy({ top: target.getBoundingClientRect().top - top, behavior: "instant" });
  });
  bar.addEventListener("keydown", ({ key }) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[key];
    if (!step) return;
    const next = tabs.at((tabs.indexOf(document.activeElement) + step) % tabs.length);
    next.focus();
    next.click();
  });
  box.prepend(bar);
  box.classList.add("tabs--on");
  select(0);
}
