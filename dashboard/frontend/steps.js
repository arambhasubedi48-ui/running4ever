// View operations use the original chronological row index, never the display rank.
function tableController(ctx) {
  const { root, $, view, data, select, listen, format } = ctx;
  const columns = [
    ["number", "Step", 0],
    ["side", "Foot"],
    ["strike", "Strike (s)", 3],
    ["toe_off", "Toe-off (s)", 3],
    ["gct_ms", "Contact (ms)", 1],
    ["flight_ms", "Flight (ms)", 1],
    ["peak_n", "Peak (N)", 0],
    ["error", "Error (ms)", 1],
    ["impulse_ns", "Impulse (N·s)", 1],
    ["step_ms", "Step (ms)", 1],
    ["stride_ms", "Stride (ms)", 1],
  ];
  const grid = root.querySelector("table"),
    body = grid.tBodies[0],
    head = grid.tHead.rows[0];
  let rows = [];
  const pageSize = 50;
  const value = (s, k) =>
    k === "error" ? s.matches[view.method]?.error : s[k];
  const side = (s) => (s === "L" ? "Left" : s === "R" ? "Right" : "Unknown");
  function render(scroll = false, focus = false) {
    head.replaceChildren();
    for (const [key, name] of columns) {
      const th = document.createElement("th"),
        b = document.createElement("button");
      th.scope = "col";
      b.type = "button";
      b.dataset.sort = key;
      if (key === view.sort)
        th.setAttribute(
          "aria-sort",
          view.dir === 1 ? "ascending" : "descending",
        );
      b.textContent = name;
      const arrow = document.createElement("span");
      arrow.textContent = view.dir === 1 ? "↑" : "↓";
      arrow.setAttribute("aria-hidden", "true");
      arrow.style.visibility = key === view.sort ? "visible" : "hidden";
      b.append(arrow);
      if (key === "error")
        b.title =
          "Signed duration error, estimate minus reference, for the selected method";
      th.append(b);
      head.append(th);
    }
    const text = $("search").value.trim(),
      foot = $("side").value;
    rows = data.steps.filter(
      (s) =>
        (!foot || s.side === foot) &&
        String(s.number).padStart(2, "0").includes(text),
    );
    if (view.sort !== "number" || view.dir === -1)
      rows.sort((a, b) => {
        const x = value(a, view.sort),
          y = value(b, view.sort);
        if (x == null || y == null)
          return Number(x == null) - Number(y == null);
        return (x < y ? -1 : x > y ? 1 : 0) * view.dir;
      });
    const rank = rows.findIndex((s) => s.number === view.row + 1);
    if (scroll && rank >= 0) view.page = Math.floor(rank / pageSize);
    const first = view.page * pageSize;
    body.replaceChildren();
    for (const s of rows.slice(first, first + pageSize)) {
      const tr = body.insertRow();
      tr.dataset.row = s.number - 1;
      const current = s.number === view.row + 1;
      if (current) tr.setAttribute("aria-current", "true");
      for (const [key, , digits] of columns) {
        const td = tr.insertCell(),
          n = value(s, key);
        if (key === "number") {
          const b = document.createElement("button");
          b.type = "button";
          b.tabIndex =
            current ||
            ((rank < first || rank >= first + pageSize) &&
              tr.sectionRowIndex === 0)
              ? 0
              : -1;
          b.setAttribute("aria-label", "Inspect step " + s.number);
          b.textContent = String(s.number).padStart(2, "0");
          td.append(b);
        } else if (key === "side") td.textContent = side(n);
        else {
          td.textContent =
            n == null
              ? "—"
              : (key === "error" && n > 0 ? "+" : "") + format(n, digits);
          td.title = n == null ? "Unavailable" : String(n);
        }
      }
    }
    if (!rows.length) {
      const td = body.insertRow().insertCell();
      td.colSpan = columns.length;
      td.className = "empty";
      td.textContent = data.steps.length
        ? "No steps match. Clear the number or change the foot filter."
        : "No complete gait events in this recording.";
    }
    $("count").textContent =
      rows.length === data.steps.length
        ? String(rows.length)
        : rows.length + " of " + data.steps.length;
    $("paging").textContent = rows.length
      ? first +
        1 +
        "–" +
        Math.min(first + pageSize, rows.length) +
        " of " +
        rows.length +
        " · Foot inferred from markers"
      : "No rows";
    $("back").disabled = view.page === 0;
    $("more").disabled = first + pageSize >= rows.length;
    const current = body.querySelector("[aria-current]");
    const panel = grid.parentElement;
    if (current && scroll) {
      const rowBox = current.getBoundingClientRect(),
        box = panel.getBoundingClientRect();
      if (rowBox.bottom > box.bottom)
        panel.scrollTop += rowBox.top - box.top - 36;
      if (rowBox.top < box.top + 36)
        panel.scrollTop += rowBox.top - box.top - 36;
    }
    if (focus && current)
      current.querySelector("button").focus({ preventScroll: true });
  }
  listen(head, "click", (e) => {
    const key = e.target.closest("button")?.dataset.sort;
    if (!key) return;
    view.dir = key === view.sort ? -view.dir : 1;
    view.sort = key;
    view.page = 0;
    render(true);
    head
      .querySelector('[data-sort="' + key + '"]')
      .focus({ preventScroll: true });
  });
  listen(body, "click", (e) => {
    const row = e.target.closest("[data-row]");
    if (row && !String(document.getSelection()))
      select(Number(row.dataset.row), false, true);
  });
  for (const id of ["side", "search"])
    listen($(id), "input", () => {
      view.page = 0;
      render();
      grid.parentElement.scrollTop = 0;
    });
  for (const [id, direction] of [
    ["back", -1],
    ["more", 1],
  ])
    listen($(id), "click", () => {
      view.page += direction;
      render();
      grid.parentElement.scrollTop = 0;
    });
  listen(grid.parentElement, "keydown", (e) => {
    if (!["ArrowDown", "ArrowUp"].includes(e.key) || !rows.length) return;
    e.preventDefault();
    e.stopPropagation();
    const here = rows.findIndex((s) => s.number === view.row + 1);
    const target =
      here < 0 || Math.floor(here / pageSize) !== view.page
        ? view.page * pageSize
        : Math.max(
            0,
            Math.min(rows.length - 1, here + (e.key === "ArrowDown" ? 1 : -1)),
          );
    select(rows[target].number - 1, false, true);
  });
  function reveal(step, focus) {
    if (!rows.some((s) => s.number === step.number)) {
      $("search").value = "";
      $("side").value = "";
    }
    render(true, focus);
  }
  return { render, reveal, side };
}
