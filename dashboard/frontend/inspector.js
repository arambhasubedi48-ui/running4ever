const marks = {
  prev: "M15 5l-7 7 7 7",
  next: "M9 5l7 7-7 7",
  save: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  in: "M10 7v6M7 10h6M15 15l6 6M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0",
  out: "M7 10h6M15 15l6 6M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0",
};
export default function inspector({
  parentElement: root,
  data,
  setStateValue,
}) {
  const $ = (id) => root.querySelector("#" + id);
  const owner = root.querySelector("[data-r4-inspector]");
  if (!owner || !data) return;
  // A fragment acknowledgment must not replace the table, focus or scroll position.
  if (owner.controller?.data === JSON.stringify(data))
    return owner.controller.destroy;
  owner.controller?.destroy();
  const ac = new AbortController();
  const listen = (target, type, callback) =>
    target.addEventListener(type, callback, { signal: ac.signal });
  const steps = data.steps;
  const format = (v, d) =>
    v == null
      ? "—"
      : v.toLocaleString("en-US", {
          minimumFractionDigits: d,
          maximumFractionDigits: d,
        });
  const start = data.time[0],
    end = data.time.at(-1);
  const prior = owner.preferences;
  const sameTrial = prior?.trial === data.trial;
  if (!sameTrial) {
    $("search").value = "";
    $("side").value = "";
  }
  const view = {
    start,
    end: Math.min(start + 2.4, end),
    row: Math.min(2, steps.length - 1),
    sort: sameTrial ? prior.view.sort : "number",
    dir: sameTrial ? prior.view.dir : 1,
    method: data.method,
    raw: sameTrial && prior.view.raw && !!data.raw.length,
    page: 0,
    ...data.focus,
  };
  owner.preferences = { trial: data.trial, view };
  let timeout;
  function persist() {
    clearTimeout(timeout);
    if (view.row < 0) return;
    timeout = setTimeout(
      () =>
        setStateValue("selection", {
          trial: data.trial,
          row: view.row,
          start: view.start,
          end: view.end,
          method: view.method,
        }),
      90,
    );
  }
  const ctx = { root, $, data, view, listen, format, select, persist };
  const table = tableController(ctx);
  const chart = plotController(ctx);
  for (const [name, path] of Object.entries(marks)) {
    $(name).innerHTML =
      '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' +
      path +
      '"/></svg>';
  }
  function item(label, n, d, unit) {
    return (
      "<dt>" +
      label +
      "</dt><dd>" +
      format(n, d) +
      (n == null ? "" : ' <span class="unit">' + unit + "</span>") +
      "</dd>"
    );
  }
  function inspect() {
    const s = steps[view.row];
    $("prev").disabled = view.row <= 0;
    $("next").disabled = view.row >= steps.length - 1;
    $("identity").innerHTML = s
      ? "<b>Step " +
        String(s.number).padStart(2, "0") +
        "</b><span>" +
        table.side(s.side) +
        " foot</span>"
      : "No step selected";
    $("detail").innerHTML = s
      ? [
          item("Foot strike", s.strike, 3, "s"),
          item("Toe-off", s.toe_off, 3, "s"),
          item("Contact time", s.gct_ms, 1, "ms"),
          item("Flight time", s.flight_ms, 1, "ms"),
          item("Peak force", s.peak_n, 0, "N"),
        ].join("")
      : "";
    $("estimates").hidden = !data.isTest || !s;
    $("notScored").hidden = data.isTest && !!s;
    $("notScored").textContent = s
      ? "Matched estimates are available for scored test steps only."
      : "Choose a trial with complete events.";
    if (!s) return;
    const pair = s.matches[view.method];
    $("prediction").innerHTML =
      pair?.status === "matched"
        ? item("Predicted contact", pair.duration, 1, "ms") +
          item(
            "Absolute error",
            pair.error == null ? null : Math.abs(pair.error),
            1,
            "ms",
          )
        : "<dt>" +
          (pair?.status === "missed"
            ? "Missed detection"
            : "No saved pairing") +
          "</dt><dd>—</dd>";
  }
  function select(i, close = false, focus = false) {
    if (i < 0 || i >= steps.length) return;
    view.row = i;
    chart.include(steps[i], close);
    inspect();
    chart.draw();
    table.reveal(steps[i], focus);
    persist();
  }
  $("level").textContent = data.threshold + " N threshold";
  $("method").value = view.method;
  listen($("method"), "change", (e) => {
    view.method = e.target.value;
    inspect();
    table.render();
    persist();
  });
  listen($("prev"), "click", () => select(view.row - 1));
  listen($("next"), "click", () => select(view.row + 1));
  listen(document, "keydown", (e) => {
    const target = e.composedPath()[0];
    if (
      e.defaultPrevented ||
      e.ctrlKey ||
      e.metaKey ||
      e.altKey ||
      e.shiftKey ||
      target.isContentEditable ||
      target.closest(
        'input,textarea,select,dialog,[role="combobox"],[role="slider"],[role="grid"],[role="radiogroup"],[role="listbox"]',
      )
    )
      return;
    if (e.key === "Escape") {
      chart.cancel();
      return;
    }
    const row = target.closest("[data-row]");
    if (
      e.key === "Enter" &&
      (row || target === $("plot") || target === document.body)
    ) {
      e.preventDefault();
      select(row ? Number(row.dataset.row) : view.row, true, !!row);
      return;
    }
    if (
      (e.key === "ArrowLeft" || e.key === "ArrowRight") &&
      (target === document.body || owner.contains(target))
    ) {
      e.preventDefault();
      select(view.row + (e.key === "ArrowRight" ? 1 : -1), false, !!row);
    }
  });
  inspect();
  chart.draw();
  table.render(true);
  const destroy = () => {
    ac.abort();
    clearTimeout(timeout);
    chart.destroy();
    delete owner.controller;
  };
  owner.controller = { data: JSON.stringify(data), destroy };
  return destroy;
}
