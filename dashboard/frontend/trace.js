// Scientific chart rendered from the stored samples at their original times.
function plotController(ctx) {
  const { $, data, view, listen, persist, select, format } = ctx;
  const svg = $("plot"),
    tip = $("tip"),
    t = data.time,
    y = data.force;
  const lo = t[0],
    hi = t.at(-1),
    full = hi - lo;
  let drag, geometry;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  // Inherit theme changes without a resize, fragment rerun, or lost pointer.
  const token = (name) => "var(--r4-" + name + ")";
  const tick = (span) => {
    const pow = 10 ** Math.floor(Math.log10(span));
    return ([1, 2, 2.5, 5, 10].find((mult) => mult * pow >= span) || 10) * pow;
  };
  function lowerBound(a, value) {
    let i = 0,
      j = a.length;
    while (i < j) {
      const m = (i + j) >>> 1;
      if (a[m] < value) i = m + 1;
      else j = m;
    }
    return i;
  }
  const steps = data.steps;
  const ends = steps.map((s) => s.toe_off);
  function at(time) {
    const i = lowerBound(ends, time);
    return i < steps.length &&
      steps[i].strike <= time &&
      steps[i].toe_off > time
      ? i
      : -1;
  }
  function setRange(a, b) {
    const length = clamp(b - a, Math.min(0.1, full), full);
    view.start = clamp(a, lo, hi - length);
    view.end = Math.min(hi, view.start + length);
  }
  function zoom(factor, center) {
    const span = view.end - view.start;
    const x0 = center ?? (view.start + view.end) / 2;
    const d = clamp(span * factor, Math.min(0.1, full), full);
    setRange(
      x0 - ((x0 - view.start) * d) / span,
      x0 + ((view.end - x0) * d) / span,
    );
    draw();
    persist();
  }
  function include(step, close = false) {
    const span = view.end - view.start;
    if (!close && step.strike >= view.start && step.toe_off <= view.end) return;
    const half = close
      ? (step.toe_off - step.strike) / 2 + 0.24
      : Math.max(span / 2, (step.toe_off - step.strike) * 0.75);
    const mid = (step.strike + step.toe_off) / 2;
    setRange(mid - half, mid + half);
  }
  function draw() {
    const width = svg.clientWidth,
      height = svg.clientHeight;
    if (!width || !height) return;
    tip.hidden = true;
    const right = width - 11,
      top = 14,
      base = height - 59,
      track = height - 22;
    const span = view.end - view.start;
    const first = Math.max(0, lowerBound(t, view.start) - 1);
    const last = Math.min(t.length - 1, lowerBound(t, view.end) + 1);
    let min = 0,
      max = Math.max(data.threshold, 1);
    for (let i = first; i <= last; i++) {
      min = Math.min(min, y[i]);
      max = Math.max(max, y[i]);
      if (view.raw) {
        min = Math.min(min, data.raw[i]);
        max = Math.max(max, data.raw[i]);
      }
    }
    const inc = tick((max - min) / Math.max(3, (base - top) / 42));
    max = Math.ceil(max / inc) * inc;
    min = Math.min(min * 1.1, -0.055 * max);
    // Reserve enough space for large readings without changing any samples.
    const left = Math.min(
      width / 3,
      Math.max(
        45,
        9 + 7 * Math.max(format(min, 0).length, format(max, 0).length),
      ),
    );
    const x = (n) => left + ((n - view.start) / span) * (right - left);
    const v = (n) => base - ((n - min) / (max - min)) * (base - top);
    geometry = { left, right, base, track, x, v, top, span };
    const ink = token("ref"),
      grid = token("border"),
      muted = token("muted");
    const blue = token("accent"),
      teal = token("teal"),
      amber = token("amber");
    const rail = token("rail"),
      white = token("surface");
    const txt = (a, b, s, fill = muted, anchor = "middle") =>
      '<text x="' +
      a +
      '" y="' +
      b +
      '" fill="' +
      fill +
      '" text-anchor="' +
      anchor +
      '">' +
      s +
      "</text>";
    const line = (a, b, c, d, stroke, extra = "") =>
      '<line x1="' +
      a +
      '" y1="' +
      b +
      '" x2="' +
      c +
      '" y2="' +
      d +
      '" stroke="' +
      stroke +
      '" ' +
      extra +
      "/>";
    const box = (a, b, w, h, fill, extra = "") =>
      '<rect x="' +
      a +
      '" y="' +
      b +
      '" width="' +
      w +
      '" height="' +
      h +
      '" fill="' +
      fill +
      '" ' +
      extra +
      "/>";
    let html =
      '<defs><clipPath id="bounds">' +
      box(left, 0, right - left, base + 3, "white") +
      "</clipPath></defs>";
    const selected = steps[view.row];
    if (selected) {
      const start = Math.max(left, x(selected.strike)),
        stop = Math.min(right, x(selected.toe_off));
      if (stop > start) {
        html += box(
          start,
          top - 6,
          stop - start,
          base - top + 6,
          blue,
          'opacity=".075"',
        );
      }
    }
    for (let n = Math.ceil(min / inc) * inc; n <= max + inc / 100; n += inc) {
      html +=
        line(left, v(n), right, v(n), grid) +
        txt(left - 8, v(n) + 4, format(n || 0, 0), muted, "end");
    }
    const dt = tick(span / Math.max(2, (right - left) / 83));
    const digits =
      [0, 1, 2, 3].find(
        (d) => Math.abs(Math.round(dt * 10 ** d) - dt * 10 ** d) < 1e-8,
      ) ?? 3;
    for (
      let n = Math.ceil(view.start / dt) * dt;
      n <= view.end + 1e-8;
      n += dt
    ) {
      html += line(x(n), top, x(n), base, grid, 'opacity="0.56"');
      html += txt(
        x(n),
        base + 19,
        n.toFixed(digits) + " s",
        muted,
        x(n) > right - 14 ? "end" : "middle",
      );
    }
    html += '<g clip-path="url(#bounds)">';
    function path(values, color, thickness, shade) {
      let d = "";
      for (let i = first; i <= last; i++)
        d += (i === first ? "M" : "L") + x(t[i]) + " " + v(values[i]) + " ";
      if (shade)
        html +=
          '<path d="' +
          d +
          "L" +
          x(t[last]) +
          " " +
          v(0) +
          " L" +
          x(t[first]) +
          " " +
          v(0) +
          ' Z" fill="' +
          color +
          '" opacity=".042"/>';
      html +=
        '<path d="' +
        d +
        '" fill="none" stroke="' +
        color +
        '" stroke-width="' +
        thickness +
        '" stroke-linejoin="round"/>';
    }
    if (view.raw) path(data.raw, muted, 1, false);
    path(y, ink, 1.85, true);
    html += line(
      left,
      v(data.threshold),
      right,
      v(data.threshold),
      muted,
      'stroke-dasharray="5 4" stroke-width="1"',
    );
    html += "</g>";
    html += txt(left - 8, track + 13, "Foot", muted, "end");
    const visible = steps.filter(
      (s) => s.toe_off >= view.start && s.strike <= view.end,
    );
    if (steps.length) {
      const a = Math.max(left, x(steps[0].strike)),
        b = Math.min(right, x(steps.at(-1).toe_off));
      if (b > a) html += box(a, track, b - a, 18, token("soft"), 'rx="3"');
    }
    for (const s of visible) {
      const row = s.number - 1,
        on = view.row === row;
      const a = x(s.strike),
        b = x(s.toe_off),
        start = Math.max(left, a),
        stop = Math.min(b, right);
      if (on) {
        html +=
          '<g clip-path="url(#bounds)"><path d="M' +
          start +
          " " +
          (top - 5) +
          "H" +
          stop +
          '" stroke="' +
          blue +
          '" stroke-width="2"/>';
        for (const p of [a, b])
          if (p >= left && p <= right)
            html += line(
              p,
              top - 5,
              p,
              base,
              blue,
              'stroke-dasharray="3 3" opacity=".65"',
            );
        html += "</g>";
      }
      const r = on ? 5 : 3.6,
        center = v(data.threshold);
      const attrs =
        ' stroke="' + white + '" stroke-width="1.2" data-contact="' + row + '"';
      if (a >= left && a <= right)
        html +=
          '<circle cx="' +
          a +
          '" cy="' +
          center +
          '" r="' +
          r +
          '" fill="' +
          teal +
          '"' +
          attrs +
          "/>";
      if (b >= left && b <= right)
        html += box(
          b - r * 0.9,
          center - r * 0.9,
          r * 1.8,
          r * 1.8,
          amber,
          attrs + ' transform="rotate(45 ' + b + " " + center + ')"',
        );
      html +=
        '<g data-contact="' +
        row +
        '">' +
        box(
          start,
          track,
          Math.max(0, stop - start),
          18,
          on ? blue : rail,
          'rx="3"',
        );
      if (stop - start > 21)
        html += txt(
          (start + stop) / 2,
          track + 13,
          ["L", "R"].includes(s.side) ? s.side : "?",
          on ? white : ink,
        );
      html += "</g>";
    }
    html +=
      '<g id="cursor" visibility="hidden" pointer-events="none">' +
      line(0, top, 0, track + 18, blue, 'stroke-dasharray="3 2"') +
      '<circle r="4" fill="' +
      blue +
      '" stroke="' +
      white +
      '" stroke-width="1.5"/></g>';
    html += box(left, top, 0, base - top, blue, 'opacity=".13" id="brush"');
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.innerHTML = html;
    $("range").textContent =
      view.start.toFixed(3) + " – " + view.end.toFixed(3) + " s";
    $("out").disabled = span >= full - 1e-8;
    $("in").disabled = span <= 0.1000001;
  }
  const position = (e) =>
    clamp(
      e.clientX - svg.getBoundingClientRect().left,
      geometry.left,
      geometry.right,
    );
  const moment = (p) =>
    view.start +
    (geometry.span * (p - geometry.left)) / (geometry.right - geometry.left);
  function hide() {
    tip.hidden = true;
    $("cursor")?.setAttribute("visibility", "hidden");
  }
  function hover(e) {
    if (!geometry) return;
    const p = position(e);
    if (drag) {
      const d = p - drag.x;
      if (Math.abs(d) > 4) drag.moved = true;
      if (drag.pan) {
        const shift = (d * geometry.span) / (geometry.right - geometry.left);
        setRange(drag.start - shift, drag.end - shift);
        draw();
      } else {
        $("brush").setAttribute("x", Math.min(drag.x, p));
        $("brush").setAttribute("width", Math.abs(d));
      }
      return;
    }
    const time = moment(p);
    let i = Math.min(t.length - 1, lowerBound(t, time));
    if (i && time - t[i - 1] < t[i] - time) i--;
    const x = geometry.x(t[i]),
      yy = geometry.v(y[i]),
      idx = at(t[i]);
    const cursor = $("cursor");
    cursor.setAttribute("transform", "translate(" + x + " 0)");
    cursor.setAttribute("visibility", "visible");
    cursor.lastChild.setAttribute("cy", yy);
    const state =
      idx >= 0
        ? "Contact · Step " + (idx + 1)
        : !steps.length || time < steps[0].strike || time >= ends.at(-1)
          ? "Outside complete steps"
          : "Flight";
    tip.innerHTML =
      t[i].toFixed(3) +
      " s<strong>" +
      format(y[i], 1) +
      " N</strong>" +
      state +
      (view.raw ? "<br>Raw " + format(data.raw[i], 1) + " N" : "");
    tip.hidden = false;
    tip.style.left =
      Math.max(
        0,
        x + tip.offsetWidth + 15 > svg.clientWidth
          ? x - tip.offsetWidth - 12
          : x + 12,
      ) + "px";
    tip.style.top =
      clamp(yy - 30, 0, svg.clientHeight - tip.offsetHeight) + "px";
  }
  function cancel() {
    if (!drag) return;
    setRange(drag.start, drag.end);
    drag = null;
    draw();
  }
  listen(svg, "pointerdown", (e) => {
    if (e.button !== 0 || !geometry) return;
    hide();
    drag = {
      x: position(e),
      pan: e.shiftKey,
      start: view.start,
      end: view.end,
      row: e.target.closest("[data-contact]")?.dataset.contact,
    };
    svg.setPointerCapture(e.pointerId);
  });
  listen(svg, "pointermove", hover);
  listen(svg, "pointerleave", hide);
  listen(svg, "pointercancel", cancel);
  listen(svg, "pointerup", (e) => {
    if (!drag) return;
    const d = drag;
    drag = null;
    const pos = position(e);
    if (d.moved) {
      if (!d.pan)
        setRange(moment(Math.min(d.x, pos)), moment(Math.max(d.x, pos)));
      draw();
      persist();
    } else {
      const row = d.row !== undefined ? Number(d.row) : at(moment(pos));
      if (row >= 0) select(row);
      else draw();
    }
  });
  listen($("in"), "click", () => zoom(0.5));
  listen($("out"), "click", () => zoom(2));
  function reset() {
    setRange(lo, hi);
    draw();
    persist();
  }
  listen($("all"), "click", reset);
  listen(document, "r4:reset", reset);
  listen(document, "r4:can-reset", (e) => e.preventDefault());
  $("showRaw").checked = view.raw;
  $("showRaw").disabled = !data.raw.length;
  listen($("showRaw"), "change", (e) => {
    view.raw = e.target.checked;
    draw();
  });
  listen($("save"), "click", () => {
    const image = svg.cloneNode(true);
    const w = svg.clientWidth,
      h = svg.clientHeight;
    image.querySelector("#cursor").remove();
    image.querySelector("#brush").remove();
    image.setAttribute("width", w);
    image.setAttribute("height", h + 66);
    image.setAttribute("viewBox", "0 -36 " + w + " " + (h + 66));
    image.setAttribute(
      "style",
      "background:" + token("surface") + ";font:12px Arial,sans-serif",
    );
    for (const [v, caption] of [
      [-13, data.trial + "  /  Vertical force (N)"],
      [
        h + 20,
        "Time (s)  ·  Strike ○    Toe-off ◇    Threshold " +
          data.threshold +
          " N",
      ],
    ]) {
      const label = document.createElementNS(svg.namespaceURI, "text");
      label.setAttribute("x", 6);
      label.setAttribute("y", v);
      label.setAttribute("fill", token("ink"));
      label.textContent = caption;
      image.appendChild(label);
    }
    const style = getComputedStyle(svg);
    const xml = new XMLSerializer()
      .serializeToString(image)
      .replace(/var\((--r4-[\w-]+)\)/g, (_, name) =>
        style.getPropertyValue(name).trim(),
      );
    const url = URL.createObjectURL(new Blob([xml], { type: "image/svg+xml" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = data.trial + "-force.svg";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  const observer = new ResizeObserver(draw);
  observer.observe(svg);
  return { draw, include, cancel, destroy: () => observer.disconnect() };
}
