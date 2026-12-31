// Trusted, fixed stroke paths. Workspace identifiers are inserted as text.
const paths = {
  search: "M17 17l4 4M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0Z",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM9 9a3 3 0 1 1 4.6 2.5Q12 12.5 12 14M12 17h.01",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  moon: "M21 13A9 9 0 0 1 11 3 9 9 0 1 0 21 13Z",
  participant:
    "M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0ZM5 21v-2a4 4 0 0 1 4-4h6a4 4 0 0 1 4 4v2",
  trial: "M2 12h5l3-9 4 18 3-9h5",
  reset: "M3 5v6h6M3 11a9 9 0 1 1 2 7",
  page: "M5 12h14M13 6l6 6-6 6",
  back: "M19 12H5m6-6-6 6 6 6",
  close: "M6 6l12 12M6 18 18 6",
  check: "M5 12l5 5L20 7",
};
const icon = (
  name,
) => `<svg width="18" height="18" viewBox="0 0 24 24" fill="none"
  stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8"
  aria-hidden="true"><path d="${paths[name]}"/></svg>`;

const aliases = {
  Overview: "inspect gait events contacts",
  "Algorithm Comparison": "compare algorithms models",
  Export: "download reports analysis",
  "Trial Explorer": "inspect steps",
};

// Prefer direct title matches, then keywords, then ordered letters (e.g. "fpa").
function score(item, query) {
  const title = item.title.toLowerCase();
  if (title.startsWith(query)) return 0;
  if (title.includes(query)) return 1;
  const tags = [item.kind, item.kind === "trial" ? item.detail : "", item.tags]
    .join(" ")
    .toLowerCase();
  if (query.split(/\s+/).every((word) => (title + " " + tags).includes(word)))
    return 2;
  let next = 0;
  // Keep digits together so RBDS003 can't match RBDS001runT35.
  for (const part of query.match(/\d+|\S/g)) {
    const pos = title.indexOf(part, next);
    if (pos < 0) return Infinity;
    next = pos + part.length;
  }
  return 3 + next;
}

function buildControls(root) {
  const accelerator = /Mac|iPhone|iPad/.test(navigator.platform)
    ? "⌘ K"
    : "Ctrl K";
  const container = document.createElement("div");
  container.innerHTML = `
    <div class="tools" role="group" aria-label="Workspace controls">
      <button id="open" aria-label="Open command menu" title="Command menu (${accelerator})"
        aria-haspopup="dialog" aria-keyshortcuts="Control+k Meta+k">
        ${icon("search")}<kbd>${accelerator}</kbd>
      </button>
      <button id="help" aria-label="Keyboard shortcuts" title="Keyboard shortcuts" aria-haspopup="dialog">
        ${icon("help")}
      </button>
      <button id="theme"></button>
    </div>
    <dialog id="menu" aria-label="Command menu">
      <header>
        <span id="search-icon">${icon("search")}</span>
        <button id="all-commands" hidden aria-label="All commands">${icon("back")}</button>
        <input autofocus id="command-search" role="combobox" aria-label="Search commands, runners and trials"
          aria-expanded="true" aria-controls="results" aria-autocomplete="list"
          autocomplete="off" autocapitalize="off" spellcheck="false">
        <button class="close" aria-label="Close command menu"><kbd>Esc</kbd></button>
      </header>
      <div id="results" role="listbox" aria-label="Commands"></div>
      <div id="empty" role="status" hidden>No matches. Try a page name, runner or trial ID.</div>
      <footer>
        <span><kbd>↑</kbd> <kbd>↓</kbd> Navigate</span>
        <span id="position" aria-hidden="true"></span>
        <span><kbd>Enter</kbd> Select</span>
      </footer>
    </dialog>
    <dialog id="shortcuts" aria-labelledby="heading">
      <header>
        <h2 id="heading">Keyboard shortcuts</h2>
        <button class="close" aria-label="Close keyboard shortcuts">${icon("close")}</button>
      </header>
      <section>
        <div>Command menu <kbd>${accelerator}</kbd></div>
        <div class="single">Search <kbd>/</kbd></div>
        <div class="single">Keyboard shortcuts <kbd>?</kbd></div>
        <div>Close dialog or cancel drag <kbd>Esc</kbd></div>
        <h3>Gait inspector</h3>
        <div>Previous or next contact <span><kbd>←</kbd> <kbd>→</kbd></span></div>
        <div>Focus selected contact <kbd>Enter</kbd></div>
        <div>Zoom into a time range <kbd>Drag</kbd></div>
        <div>Pan the signal <kbd>Shift + Drag</kbd></div>
      </section>
      <footer><label><input type="checkbox" checked>Enable / and ? shortcuts</label></footer>
    </dialog>`;
  root.appendChild(container);
  const find = (selector) => container.querySelector(selector);
  const menu = find("#menu"),
    shortcuts = find("#shortcuts"),
    theme = find("#theme");
  const input = find("#command-search"),
    list = find("#results"),
    toggle = find("[type=checkbox]");
  let commands, options, send, matches, index, scope;

  function highlight(i, scroll = true) {
    list.children[index]?.setAttribute("aria-selected", "false");
    index = i;
    const row = list.children[i];
    find("#position").textContent = row ? `${i + 1} / ${matches.length}` : "";
    if (!row) return input.removeAttribute("aria-activedescendant");
    row.setAttribute("aria-selected", "true");
    input.setAttribute("aria-activedescendant", row.id);
    if (scroll) row.scrollIntoView({ block: "nearest" });
  }

  function filter() {
    const query = input.value.trim().toLowerCase();
    const items = scope
      ? options.filter((o) => o.kind === scope)
      : query
        ? commands.concat(options)
        : commands;
    matches = query
      ? items
          .map((item) => ({ item, rank: score(item, query) }))
          .filter((hit) => Number.isFinite(hit.rank))
          .sort((a, b) => a.rank - b.rank)
          .map((hit) => hit.item)
      : items;
    list.replaceChildren(
      ...matches.map((item, i) => {
        const row = document.createElement("div");
        row.id = `option-${i}`;
        row.setAttribute("role", "option");
        if (item.current) row.setAttribute("aria-current", "true");
        if (
          !query &&
          !scope &&
          item.kind === "page" &&
          matches[i - 1]?.kind !== "page" &&
          i > 0
        ) {
          row.className = "start-pages";
        }
        row.innerHTML = `${icon(item.kind)}<span></span><small></small>${item.current ? icon("check") : ""}`;
        row.querySelector("span").textContent = item.title;
        row.querySelector("small").textContent = item.detail || "";
        row.title = [item.title, item.detail].filter(Boolean).join(" · ");
        row.onpointermove = (event) => {
          if (event.pointerType === "mouse" && i !== index) highlight(i, false);
        };
        row.onmousedown = (event) => event.preventDefault();
        row.onclick = () => run(item);
        return row;
      }),
    );
    find("#empty").hidden = matches.length > 0;
    highlight(0);
  }

  function browse(kind) {
    scope = kind;
    find("#all-commands").hidden = !kind;
    find("#search-icon").hidden = !!kind;
    input.placeholder =
      kind === "participant"
        ? "Search participants"
        : kind === "trial"
          ? "Search trials by ID or speed"
          : "Search commands, runners and trials";
    input.setAttribute("aria-label", input.placeholder);
    input.value = "";
    if (!menu.open) {
      // An inspector with a loaded trace advertises this action on demand.
      commands = commands.filter((item) => item.kind !== "reset");
      if (
        !document.dispatchEvent(new Event("r4:can-reset", { cancelable: true }))
      ) {
        commands.splice(2, 0, {
          kind: "reset",
          title: "Reset gait inspector",
          tags: "zoom plot trial signal visualization",
        });
      }
      menu.showModal();
    }
    input.focus();
    filter();
  }

  function run(item) {
    if (item.browse) return browse(item.kind);
    menu.close();
    if (item.kind === "help") shortcuts.showModal();
    else if (item.kind === "reset")
      document.dispatchEvent(new CustomEvent("r4:reset"));
    else if (!item.current) send("command", item.key);
  }

  input.oninput = filter;
  input.onkeydown = (event) => {
    if (event.isComposing || event.ctrlKey || event.metaKey || event.altKey)
      return;
    const { key } = event;
    if (key === "Backspace" && scope && !input.value) browse();
    else if (key === "Enter" && matches.length) run(matches[index]);
    else if (["ArrowDown", "ArrowUp"].includes(key) && matches.length) {
      const delta = key === "ArrowDown" ? 1 : -1;
      highlight((index + delta + matches.length) % matches.length);
    } else return;
    event.preventDefault();
    event.stopPropagation();
  };
  for (const dialog of [menu, shortcuts]) {
    dialog.querySelector(".close").onclick = () => dialog.close();
    dialog.onclick = (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (
        event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom
      )
        dialog.close();
    };
  }
  find("#open").onclick = find("#all-commands").onclick = () => browse();
  find("#help").onclick = () => shortcuts.showModal();
  theme.onclick = () => send("command", "theme");

  const preference = "running4ever.singleKeyShortcuts";
  try {
    toggle.checked = localStorage.getItem(preference) !== "false";
  } catch {
    /* Storage may be disabled. The checkbox still works in this session. */
  }
  toggle.onchange = () => {
    try {
      localStorage.setItem(preference, String(toggle.checked));
    } catch {
      /* Keep the in-memory preference. */
    }
  };

  function shortcut(event) {
    if (
      event.defaultPrevented ||
      event.repeat ||
      event.isComposing ||
      event.altKey ||
      menu.open ||
      shortcuts.open ||
      !container.isConnected
    )
      return;
    const modified = event.ctrlKey || event.metaKey;
    const key = event.key;
    const open = modified && !event.shiftKey && key.toLowerCase() === "k";
    if (!open && (modified || !toggle.checked || !["/", "?"].includes(key)))
      return;
    // Radios and checkboxes can retain focus after changing pages or overlays.
    const editing =
      'input:not([type="radio"], [type="checkbox"], [type="button"]), textarea, select, ' +
      'dialog, [role="combobox"], [role="textbox"], [role="grid"], [aria-modal="true"]';
    if (
      event
        .composedPath()
        .some((node) => node.isContentEditable || node.matches?.(editing))
    )
      return;
    event.preventDefault();
    event.stopPropagation();
    if (key === "?") shortcuts.showModal();
    else browse();
  }
  document.addEventListener("keydown", shortcut, true);

  return {
    update({ data, setTriggerValue }) {
      send = setTriggerValue;
      options = data.options;
      const mode = data.dark ? "sun" : "moon";
      theme.title = `Switch to ${data.dark ? "light" : "dark"} theme`;
      theme.setAttribute("aria-label", theme.title);
      theme.innerHTML = icon(mode);
      commands = [];
      if (options.length) {
        commands.push(
          {
            title: "Switch participant",
            kind: "participant",
            tags: "runner",
            browse: true,
          },
          { title: "Switch trial", kind: "trial", tags: "speed", browse: true },
        );
      }
      commands.push(
        ...data.pages.map((page) => ({
          key: page,
          title: page,
          kind: "page",
          tags: aliases[page],
          current: page === data.page,
        })),
      );
      commands.push(
        { key: "theme", title: theme.title, kind: mode, tags: "change theme" },
        { kind: "help", title: "Keyboard shortcuts", tags: "help" },
      );
      if (menu.open) filter();
    },
    destroy() {
      document.removeEventListener("keydown", shortcut, true);
      container.remove();
    },
  };
}

// Streamlit can update data without unmounting the shadow root.
export default function render(component) {
  const root = component.parentElement;
  const controls = (root.commands ??= buildControls(root));
  controls.update(component);
  return () => {
    controls.destroy();
    delete root.commands;
  };
}
