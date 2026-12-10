// The solve flowsheet (docs/src/flowsheet.md). Draws flowsheet.json, which
// scripts/build-flowsheet.py generates from docs/flowsheet/sheets/*.toml.
// No dependencies: SVG drawn by hand, state in the URL hash.
(function () {
  "use strict";

  const app = document.getElementById("flowsheet-app");
  if (!app) return;
  const SVG = "http://www.w3.org/2000/svg";
  const STATE = {
    data: null,
    sheet: null,
    selected: null,
    options: {}, // option -> chosen value ("" = any)
    status: "",
    traces: [null, null], // [{name, report, lit:Set}]
    query: "",
    zoom: 1,
  };

  // ------------------------------------------------------------- utilities
  const SVG_TAGS = new Set(["svg", "g", "rect", "path", "polygon", "text", "tspan", "defs", "marker", "circle"]);
  // HTML elements, except the tags that only exist in SVG. `<a>` and
  // `<title>` exist in both, so inside the drawing use sv() for them.
  function el(tag, attrs, ...kids) { return make(SVG_TAGS.has(tag), tag, attrs, kids); }
  function sv(tag, attrs, ...kids) { return make(true, tag, attrs, kids); }
  function make(isSvg, tag, attrs, kids) {
    const n = isSvg ? document.createElementNS(SVG, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") n.setAttribute("class", v);
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (k === "text") n.textContent = v;
      else n.setAttribute(k, v);
    }
    for (const k of kids.flat()) {
      if (k === null || k === undefined || k === false) continue;
      n.appendChild(typeof k === "string" ? document.createTextNode(k) : k);
    }
    return n;
  }
  // replaceChildren() would print a null child as the text "null".
  function fill(node, ...kids) {
    node.replaceChildren(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false));
  }
  const gh = (n) => `https://github.com/${STATE.data.repo}/issues/${n}`;
  const optInfo = (o) => (STATE.data.options && STATE.data.options[o]) || {};
  function optionItem(o) {
    const info = optInfo(o);
    const name = el("code", {}, o);
    return el("li", {},
      info.href ? el("a", { href: info.href, title: "Where the docs discuss it" }, name) : name,
      info.default ? el("span", { class: "fs-muted" }, ` (default ${info.default})`) : null,
      info.desc ? el("div", { class: "fs-optdesc" }, info.desc) : null);
  }

  function wrap(label, max) {
    const words = label.split(/\s+/);
    const lines = [""];
    for (const w of words) {
      const cur = lines[lines.length - 1];
      if (cur && (cur + " " + w).length > max) lines.push(w);
      else lines[lines.length - 1] = cur ? cur + " " + w : w;
    }
    return lines.slice(0, 3);
  }

  // ------------------------------------------------------------- trace rules
  function getPath(obj, path) {
    let v = obj;
    for (const k of path.split(".")) {
      if (v === null || v === undefined) return undefined;
      v = v[k];
    }
    return v;
  }
  function truthy(v) {
    if (v === undefined || v === null || v === false || v === 0 || v === "") return false;
    if (Array.isArray(v)) return v.length > 0;
    if (typeof v === "object") return Object.keys(v).length > 0;
    return true;
  }
  const RULE = /^\s*([A-Za-z_][\w.]*)\s*(?:(==|!=|>=|<=|>|<|\bin\b)\s*(.+?))?\s*$/;
  function holds(rule, report) {
    const m = RULE.exec(rule);
    if (!m) return false;
    const v = getPath(report, m[1]);
    if (!m[2]) return truthy(v);
    let lit;
    try { lit = JSON.parse(m[3].replace(/'/g, '"')); } catch (e) { return false; }
    switch (m[2]) {
      case "==": return v === lit;
      case "!=": return v !== lit;
      case ">": return typeof v === "number" && v > lit;
      case ">=": return typeof v === "number" && v >= lit;
      case "<": return typeof v === "number" && v < lit;
      case "<=": return typeof v === "number" && v <= lit;
      case "in": return Array.isArray(lit) && lit.includes(v);
    }
    return false;
  }
  // Which boxes a report lights. Conservative by design: a box lights only
  // where the report says so, or where the path leaves no doubt.
  //  - A box with rules follows them; a box whose rules fail blocks the rest.
  //  - Upstream of a lit box, a box without rules lights when it is the only
  //    live way in: at a merge the report cannot say which branch came.
  //  - Downstream, a box without rules lights until a decision box or an
  //    option-gated edge: the report does not record which branch was taken.
  //  - Loop-back, failure and optional edges never propagate.
  //  - A sheet lights only when the box that opens it from its parent sheet
  //    is lit. Its entry box (nothing leads in but loops back) then counts
  //    as lit, if there is exactly one: with several, which was used is unknown.
  function litSet(report) {
    const lit = new Set();
    const sheets = STATE.data.sheets;
    const openers = {}; // sheet -> ["parent.node", ...]: its parent sheet's boxes that open it
    for (const sh of Object.values(sheets))
      for (const n of sh.nodes)
        if (n.sheet && sheets[n.sheet].parent === sh.id) (openers[n.sheet] = openers[n.sheet] || []).push(sh.id + "." + n.id);
    // the top first, then breadth-first, so openers are decided before the
    // sheets they open (a second pass settles sheets opened from later ones)
    const order = [];
    const q = [STATE.data.top];
    while (q.length) {
      const sid = q.shift();
      if (order.includes(sid)) continue;
      order.push(sid);
      for (const n of sheets[sid].nodes) if (n.sheet) q.push(n.sheet);
    }
    for (let pass = 0; pass < 2; pass++)
      for (const sid of order) {
        if (sid !== STATE.data.top && !(openers[sid] || []).some((k) => lit.has(k))) continue;
        const sh = sheets[sid];
        const state = {}; // id -> true | false; absent = no rules
        for (const n of sh.nodes) if (n.trace && n.trace.length) state[n.id] = n.trace.every((r) => holds(r, report));
        const flows = sh.edges.filter((e) => !e.back && !["retry", "fail", "optional"].includes(e.kind) && state[e.from] !== false);
        const kind = Object.fromEntries(sh.nodes.map((n) => [n.id, n.kind]));
        const on = new Set(sh.nodes.filter((n) => state[n.id] === true).map((n) => n.id));
        if (sid !== STATE.data.top) {
          const into = new Set(sh.edges.filter((e) => !e.back).map((e) => e.to));
          const entries = sh.nodes.filter((n) => !into.has(n.id));
          if (entries.length === 1 && state[entries[0].id] !== false) on.add(entries[0].id);
        }
        let grew = true;
        while (grew) {
          grew = false;
          for (const v of [...on]) {
            const ins = flows.filter((e) => e.to === v);
            if (ins.length === 1 && state[ins[0].from] === undefined && !on.has(ins[0].from)) { on.add(ins[0].from); grew = true; }
            if (kind[v] === "decision") continue;
            for (const e of flows)
              if (e.from === v && !e.option && state[e.to] === undefined && !on.has(e.to)) { on.add(e.to); grew = true; }
          }
        }
        for (const id of on) lit.add(sid + "." + id);
      }
    return lit;
  }

  // ------------------------------------------------------------- statuses
  function statusSheets() {
    // sheet -> set of statuses reachable inside it (for sheet nodes)
    const sheets = STATE.data.sheets;
    const memo = {};
    function inside(sid, seen) {
      if (memo[sid]) return memo[sid];
      const s = new Set();
      if (seen.has(sid)) return s;
      seen.add(sid);
      for (const n of sheets[sid].nodes) {
        (n.exits || []).forEach((x) => s.add(x));
        if (n.sheet) inside(n.sheet, seen).forEach((x) => s.add(x));
      }
      return (memo[sid] = s);
    }
    for (const sid of Object.keys(sheets)) inside(sid, new Set());
    return memo;
  }
  function producesStatus(n, st) {
    if (!st) return false;
    if ((n.exits || []).includes(st)) return true;
    return !!(n.sheet && STATE.statusIn[n.sheet] && STATE.statusIn[n.sheet].has(st));
  }

  // ------------------------------------------------------------- options
  function allOptions() {
    const m = new Map();
    for (const sh of Object.values(STATE.data.sheets))
      for (const e of sh.edges)
        if (e.option) {
          if (!m.has(e.option)) m.set(e.option, new Set());
          e.values.forEach((v) => m.get(e.option).add(v));
        }
    return m;
  }
  function edgeEnabled(e) {
    if (!e.option) return true;
    const v = STATE.options[e.option];
    return !v || e.values.includes(v);
  }
  function reachable(sheet) {
    const incoming = new Set(sheet.edges.filter((e) => !e.back).map((e) => e.to));
    const starts = sheet.nodes.filter((n) => !incoming.has(n.id)).map((n) => n.id);
    const seen = new Set(starts);
    const q = [...starts];
    while (q.length) {
      const u = q.shift();
      for (const e of sheet.edges)
        if (e.from === u && edgeEnabled(e) && !seen.has(e.to)) { seen.add(e.to); q.push(e.to); }
    }
    return seen;
  }

  // ------------------------------------------------------------- drawing
  function shape(n) {
    const { x, y, w, h } = n;
    const cls = `fs-shape fs-${n.kind}`;
    if (n.kind === "decision") {
      const k = 14;
      return el("polygon", { class: cls, points: `${x + k},${y} ${x + w - k},${y} ${x + w},${y + h / 2} ${x + w - k},${y + h} ${x + k},${y + h} ${x},${y + h / 2}` });
    }
    if (n.kind === "data") {
      const k = 12;
      return el("polygon", { class: cls, points: `${x + k},${y} ${x + w},${y} ${x + w - k},${y + h} ${x},${y + h}` });
    }
    const rx = n.kind === "exit" || n.kind === "input" ? h / 2 : 6;
    return el("rect", { class: cls, x, y, width: w, height: h, rx });
  }

  // A point on a cubic Bezier, where an edge's label goes.
  function bez(x0, y0, x1, y1, x2, y2, x3, y3, t) {
    const u = 1 - t, a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
    return { mx: a * x0 + b * x1 + c * x2 + d * x3, my: a * y0 + b * y1 + c * y2 + d * y3 };
  }
  function edgePath(sheet, e, a, b, k) {
    const tb = sheet.direction === "TB";
    if (!e.back) {
      // source exit, the waypoints of a long edge, target entry
      const pts = tb
        ? [[a.x + a.w / 2, a.y + a.h], ...(e.points || []), [b.x + b.w / 2, b.y]]
        : [[a.x + a.w, a.y + a.h / 2], ...(e.points || []), [b.x, b.y + b.h / 2]];
      let d = `M${pts[0][0]},${pts[0][1]}`;
      for (let i = 1; i < pts.length; i++) {
        const [x1, y1] = pts[i - 1], [x2, y2] = pts[i];
        // inside a waypoint (odd i): a straight run past the boxes beside it
        if (e.points && i % 2 === 0 && i < pts.length - 1) { d += ` L${x2},${y2}`; continue; }
        if (tb) { const k = Math.max(18, (y2 - y1) / 2); d += ` C${x1},${y1 + k} ${x2},${y2 - k} ${x2},${y2}`; }
        else { const k = Math.max(18, (x2 - x1) / 2); d += ` C${x1 + k},${y1} ${x2 - k},${y2} ${x2},${y2}`; }
      }
      if (e.points && e.points.length) {
        // label on the middle waypoint's run
        const m = Math.floor(e.points.length / 4) * 2;
        const [px, py] = e.points[m], [qx, qy] = e.points[m + 1];
        return { d, mx: (px + qx) / 2 + (tb ? 0 : 0), my: (py + qy) / 2 + 4 };
      }
      const [x1, y1] = pts[0], [x2, y2] = pts[1];
      if (tb) { const k = Math.max(18, (y2 - y1) / 2); return { d, ...bez(x1, y1, x1, y1 + k, x2, y2 - k, x2, y2, 0.62) }; }
      const k = Math.max(18, (x2 - x1) / 2);
      return { d, ...bez(x1, y1, x1 + k, y1, x2 - k, y2, x2, y2, 0.5) };
    }
    // back edge: an arc around the outside, below (LR) or right (TB)
    const depth = 34 + 16 * k;
    if (tb) {
      const x1 = a.x + a.w, y1 = a.y + a.h / 2, x2 = b.x + b.w, y2 = b.y + b.h / 2;
      const xo = Math.max(x1, x2) + depth;
      return { d: `M${x1},${y1} C${xo},${y1} ${xo},${y2} ${x2},${y2}`, mx: xo - 8, my: (y1 + y2) / 2 };
    }
    const x1 = a.x + a.w / 2, y1 = a.y + a.h, x2 = b.x + b.w / 2, y2 = b.y + b.h;
    const yo = Math.max(y1, y2) + depth;
    return { d: `M${x1},${y1} C${x1},${yo} ${x2},${yo} ${x2},${y2}`, mx: (x1 + x2) / 2, my: yo - 6 };
  }

  function draw() {
    const sheet = STATE.data.sheets[STATE.sheet];
    const byId = Object.fromEntries(sheet.nodes.map((n) => [n.id, n]));
    const live = reachable(sheet);
    const [w, h] = sheet.size;
    const svg = el("svg", {
      class: "fs-svg",
      viewBox: `0 0 ${w} ${h}`,
      width: Math.round(w * STATE.zoom),
      height: Math.round(h * STATE.zoom),
      role: "img",
      "aria-label": `Flowsheet: ${sheet.title}`,
    });
    const defs = el("defs");
    for (const k of ["normal", "retry", "fail", "optional", "off"])
      defs.appendChild(el("marker", { id: `fs-arrow-${k}`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" },
        el("path", { d: "M0,0 L10,5 L0,10 z", class: `fs-arrowhead fs-ah-${k}` })));
    svg.appendChild(defs);

    // edges first, under the nodes
    let backCount = 0;
    const edgeLayer = el("g", { class: "fs-edges" });
    const labelLayer = el("g", { class: "fs-edge-labels" });
    for (const e of sheet.edges) {
      const a = byId[e.from], b = byId[e.to];
      if (!a || !b) continue;
      const on = edgeEnabled(e) && live.has(e.from);
      const g = geomFor(sheet, e, a, b, e.back ? backCount++ : 0);
      const kind = on ? e.kind : "off";
      const title = [e.label, e.when, e.option ? `${e.option} = ${e.values.join(" | ")}` : null].filter(Boolean).join("\n");
      edgeLayer.appendChild(el("path", { class: `fs-edge fs-edge-${e.kind}${on ? "" : " fs-off"}`, d: g.d, "marker-end": `url(#fs-arrow-${kind})` },
        title ? sv("title", { text: title }) : null));
      if (e.label) {
        const t = el("text", { class: `fs-edge-label${on ? "" : " fs-off"}`, x: g.mx, y: g.my - 4, "text-anchor": "middle" }, e.label);
        if (title) t.appendChild(sv("title", { text: title }));
        labelLayer.appendChild(t);
      }
    }
    svg.appendChild(edgeLayer);

    const nodeLayer = el("g", { class: "fs-nodes" });
    for (const n of sheet.nodes) {
      const key = STATE.sheet + "." + n.id;
      const cls = ["fs-node", `fs-kind-${n.kind}`];
      if (!live.has(n.id)) cls.push("fs-off");
      if (n.sheet) cls.push("fs-has-sheet");
      if (STATE.selected === n.id) cls.push("fs-selected");
      if (STATE.status && producesStatus(n, STATE.status)) cls.push("fs-status-hit");
      if (STATE.query && matches(n, STATE.query)) cls.push("fs-search-hit");
      const [ta, tb] = STATE.traces;
      const la = ta && ta.lit.has(key), lb = tb && tb.lit.has(key);
      if (la && lb) cls.push("fs-lit-both");
      else if (la) cls.push("fs-lit-a");
      else if (lb) cls.push("fs-lit-b");
      if ((ta || tb) && !la && !lb && (n.trace && n.trace.length)) cls.push("fs-unlit");

      const g = el("g", {
        class: cls.join(" "),
        tabindex: 0,
        role: "button",
        "aria-label": `${n.label}${n.sheet ? " (opens a sheet)" : ""}`,
        "data-id": n.id,
        onclick: (ev) => { ev.stopPropagation(); activate(n); },
        onkeydown: (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); activate(n); } },
        onmouseenter: (ev) => showTip(n, ev.currentTarget),
        onmouseleave: () => hideTipSoon(),
        onfocus: (ev) => showTip(n, ev.currentTarget),
        onblur: () => hideTipSoon(),
      });
      g.appendChild(shape(n));
      const lines = wrap(n.label, 22);
      const cx = n.x + n.w / 2, cy = n.y + n.h / 2 - (lines.length - 1) * 8 + 4;
      const text = el("text", { class: "fs-label", x: cx, y: cy, "text-anchor": "middle" });
      lines.forEach((ln, i) => text.appendChild(el("tspan", { x: cx, dy: i ? 16 : 0 }, ln)));
      g.appendChild(text);
      if (n.code && n.code.length) {
        const a = sv("a", { href: n.code[0].url, target: "_blank", rel: "noopener", class: "fs-codelink", onclick: (ev) => ev.stopPropagation() },
          sv("title", { text: `Source: ${n.code[0].path}${n.code[0].line ? ":" + n.code[0].line : ""}` }),
          el("text", { x: n.x + n.w - 6, y: n.y + 13, "text-anchor": "end" }, "</>"));
        g.appendChild(a);
      }
      if (n.sheet) g.appendChild(el("text", { class: "fs-enter", x: n.x + n.w - 7, y: n.y + n.h - 6, "text-anchor": "end" }, "open ▸"));
      if (n.kind === "exit" && n.exits && n.exits.length)
        g.appendChild(el("text", { class: "fs-exitcount", x: n.x + 9, y: n.y + n.h - 6 }, `${n.exits.length} status${n.exits.length > 1 ? "es" : ""}`));
      nodeLayer.appendChild(g);
    }
    svg.appendChild(nodeLayer);
    svg.appendChild(labelLayer);
    svg.addEventListener("click", () => select(null));
    fill(STATE.canvas, svg);
  }
  function geomFor(sheet, e, a, b, k) { return edgePath(sheet, e, a, b, k); }

  function matches(n, q) {
    q = q.toLowerCase();
    return [n.label, n.desc, ...(n.options || []), ...(n.code || []).map((c) => c.label + " " + c.path), n.ipopt || "", ...(n.exits || [])]
      .some((s) => s && s.toLowerCase().includes(q));
  }

  // ------------------------------------------------------------- tooltip
  // The tip is pinned beside the box it describes, not to the pointer, and
  // stays open while the pointer travels into it, so its links can be clicked.
  function showTip(n, box) {
    const t = STATE.tip;
    clearTimeout(STATE.tipTimer);
    if (STATE.tipFor === n && !t.hidden) return;
    STATE.tipFor = n;
    const link = (href, text, ext) => el("a", ext ? { href, target: "_blank", rel: "noopener" } : { href }, text);
    const code = (n.code || []).slice(0, 3).map((c) => el("li", {}, link(c.url, el("code", {}, c.label), true)));
    const docs = (n.docs || []).slice(0, 3).map((d) => el("li", {}, link(d.href, d.label)));
    fill(t,
      el("div", { class: "fs-tip-title" }, n.label, el("span", { class: "fs-tip-kind" }, n.kind)),
      el("div", { class: "fs-tip-desc" }, n.desc),
      n.options && n.options.length ? el("div", { class: "fs-tip-meta" }, "Options: ", n.options.join(", ")) : null,
      n.ipopt ? el("div", { class: "fs-tip-meta" }, "Ipopt: ", n.ipopt) : null,
      code.length ? el("div", { class: "fs-tip-links" }, el("span", { class: "fs-tip-head" }, "Source"), el("ul", {}, code)) : null,
      docs.length ? el("div", { class: "fs-tip-links" }, el("span", { class: "fs-tip-head" }, "Docs"), el("ul", {}, docs)) : null,
      el("div", { class: "fs-tip-hint" }, n.sheet
        ? el("a", { href: "#", onclick: (ev) => { ev.preventDefault(); go(n.sheet, null); } }, `Open “${STATE.data.sheets[n.sheet].title}” ▸`)
        : el("a", { href: "#", onclick: (ev) => { ev.preventDefault(); hideTip(); select(n.id); } }, "Show all details ▸")),
    );
    t.hidden = false;
    const r = box.getBoundingClientRect(), tr = t.getBoundingClientRect();
    const vw = window.innerWidth, vh = window.innerHeight;
    // Right of the box if it fits, else left of it, else below it.
    let x = r.right + 8, y = r.top;
    if (x + tr.width > vw - 8) x = r.left - tr.width - 8;
    if (x < 8) { x = Math.min(Math.max(8, r.left), vw - tr.width - 8); y = r.bottom + 8; }
    if (y + tr.height > vh - 8) y = Math.max(8, vh - tr.height - 8);
    t.style.left = x + "px";
    t.style.top = y + "px";
  }
  function hideTipSoon() {
    clearTimeout(STATE.tipTimer);
    STATE.tipTimer = setTimeout(hideTip, 350);
  }
  function hideTip() { clearTimeout(STATE.tipTimer); STATE.tip.hidden = true; STATE.tipFor = null; }

  // ------------------------------------------------------------- details panel
  function select(id) {
    STATE.selected = id;
    renderPanel();
    draw();
    writeHash();
  }
  function activate(n) {
    if (n.sheet) go(n.sheet, null);
    else select(n.id);
  }
  function renderPanel() {
    const p = STATE.panel;
    const sheet = STATE.data.sheets[STATE.sheet];
    const n = sheet.nodes.find((x) => x.id === STATE.selected);
    if (!n) {
      fill(p, 
        el("h3", {}, sheet.title),
        sheet.summary ? el("p", {}, sheet.summary) : null,
        el("p", { class: "fs-muted" }, "Hover a box for what it does. Click a box for its links; boxes marked “open ▸” lead into their own sheet."),
        traceSummary(),
      );
      return;
    }
    const sec = (title, items) => items && items.length ? el("div", { class: "fs-sec" }, el("h4", {}, title), el("ul", {}, items)) : null;
    const key = STATE.sheet + "." + n.id;
    fill(p, 
      el("h3", {}, n.label),
      el("div", { class: "fs-kindtag" }, n.kind),
      el("p", {}, n.desc),
      n.sheet ? el("p", {}, el("button", { class: "fs-btn", onclick: () => go(n.sheet, null) }, `Open “${STATE.data.sheets[n.sheet].title}” ▸`)) : null,
      sec("Source", (n.code || []).map((c) => el("li", {}, el("a", { href: c.url, target: "_blank", rel: "noopener" }, el("code", {}, c.label)), el("span", { class: "fs-muted" }, ` ${c.path}${c.line ? ":" + c.line : ""}`)))),
      sec("Options", (n.options || []).map(optionItem)),
      sec("Documentation", (n.docs || []).map((d) => el("li", {}, el("a", { href: d.href }, d.label)))),
      sec("Can end with", (n.exits || []).map((s) => el("li", {}, el("a", { href: "#", onclick: (ev) => { ev.preventDefault(); setStatus(s); } }, el("code", {}, s))))),
      n.ipopt ? sec("Upstream Ipopt", [el("li", {}, el("code", {}, n.ipopt))]) : null,
      sec("Issues", (n.issues || []).map((i) => el("li", {}, el("a", { href: gh(i), target: "_blank", rel: "noopener" }, `#${i}`)))),
      n.trace && n.trace.length ? sec("Lit by a report when", n.trace.map((r) => el("li", {}, el("code", {}, r)))) : null,
      STATE.traces.some(Boolean) ? el("p", { class: "fs-muted" }, STATE.traces.map((t, i) => t ? `${i ? "B" : "A"}: ${t.lit.has(key) ? "on this path" : "not on this path"}` : null).filter(Boolean).join(" · ")) : null,
    );
  }

  // ------------------------------------------------------------- navigation
  function crumbs() {
    const path = [];
    for (let s = STATE.sheet; s; s = STATE.data.sheets[s].parent) path.unshift(s);
    fill(STATE.crumbs, ...path.flatMap((s, i) => {
      const last = i === path.length - 1;
      const item = last ? el("span", { class: "fs-crumb-here" }, STATE.data.sheets[s].title)
        : el("a", { href: "#", onclick: (ev) => { ev.preventDefault(); go(s, null); } }, STATE.data.sheets[s].title);
      return i ? [el("span", { class: "fs-crumb-sep" }, " › "), item] : [item];
    }));
  }
  function go(sheet, node) {
    if (!STATE.data.sheets[sheet]) sheet = STATE.data.top;
    STATE.sheet = sheet;
    STATE.selected = node;
    hideTip();
    crumbs();
    renderPanel();
    draw();
    writeHash();
  }
  function writeHash() {
    const h = `#sheet=${encodeURIComponent(STATE.sheet)}${STATE.selected ? "&node=" + encodeURIComponent(STATE.selected) : ""}`;
    if (location.hash !== h) history.replaceState(null, "", h);
  }
  function readHash() {
    const q = new URLSearchParams(location.hash.slice(1));
    return [q.get("sheet") || STATE.data.top, q.get("node")];
  }

  // ------------------------------------------------------------- controls
  function setStatus(s) {
    STATE.status = s;
    STATE.statusSel.value = s;
    draw();
  }
  function searchResults() {
    const q = STATE.query.trim();
    const box = STATE.results;
    if (q.length < 2) { box.hidden = true; return; }
    const hits = [];
    for (const sh of Object.values(STATE.data.sheets))
      for (const n of sh.nodes) if (matches(n, q)) hits.push([sh, n]);
    fill(box, ...(hits.length ? hits.slice(0, 40).map(([sh, n]) =>
      el("li", {}, el("a", { href: "#", onclick: (ev) => { ev.preventDefault(); box.hidden = true; go(sh.id, n.id); } },
        el("strong", {}, n.label), el("span", { class: "fs-muted" }, ` — ${sh.title}`)))) : [el("li", { class: "fs-muted" }, "No matches")]));
    box.hidden = false;
  }
  function traceSummary() {
    const rows = STATE.traces.map((t, i) => {
      if (!t) return null;
      const r = t.report, s = r.solution || {}, st = r.statistics || {};
      const bits = [s.status_upstream || s.status, s.engine && `engine ${s.engine}`, st.iteration_count !== undefined && `${st.iteration_count} iterations`,
        st.restoration_calls ? `${st.restoration_calls} restoration call(s)` : null, r.second_opinion ? "second-opinion ladder ran" : null].filter(Boolean);
      return el("li", { class: i ? "fs-tr-b" : "fs-tr-a" }, el("strong", {}, `${i ? "B" : "A"} · ${t.name}: `), bits.join(", "));
    }).filter(Boolean);
    return rows.length ? el("div", { class: "fs-sec" }, el("h4", {}, "Loaded reports"), el("ul", {}, rows)) : null;
  }
  function loadReport(slot, file) {
    const rd = new FileReader();
    rd.onload = () => {
      let report;
      try { report = JSON.parse(rd.result); } catch (e) { alertMsg(`${file.name} is not JSON`); return; }
      if (!report.solution || !report.statistics) { alertMsg(`${file.name} does not look like a pounce.solve-report (no solution/statistics)`); return; }
      STATE.traces[slot] = { name: file.name, report, lit: litSet(report) };
      STATE.msg.textContent = "";
      renderTraceButtons();
      renderPanel();
      draw();
    };
    rd.readAsText(file);
  }
  function alertMsg(m) { STATE.msg.textContent = m; }
  function renderTraceButtons() {
    fill(STATE.traceBtns, ...[0, 1].map((slot) => {
      const t = STATE.traces[slot];
      const input = el("input", { type: "file", accept: ".json,application/json", hidden: true, onchange: (ev) => ev.target.files[0] && loadReport(slot, ev.target.files[0]) });
      const label = t ? `${slot ? "B" : "A"}: ${t.name}` : slot ? "Compare with B…" : "Load solve report…";
      return el("span", { class: `fs-trace-slot fs-tr-${slot ? "b" : "a"}` },
        el("button", { class: "fs-btn", onclick: () => input.click(), title: "A pounce --json report (pounce.solve-report/v1)" }, label), input,
        t ? el("button", { class: "fs-btn fs-x", title: "Clear", onclick: () => { STATE.traces[slot] = null; renderTraceButtons(); renderPanel(); draw(); } }, "×") : null);
    }));
  }

  function buildUI() {
    const opts = allOptions();
    const statuses = [...new Set(Object.values(STATE.data.sheets).flatMap((s) => s.nodes.flatMap((n) => n.exits || [])))].sort();
    STATE.crumbs = el("nav", { class: "fs-crumbs", "aria-label": "Sheet path" });
    STATE.results = el("ul", { class: "fs-results", hidden: true });
    const search = el("input", { type: "search", class: "fs-search", placeholder: "Search steps, options, functions…", "aria-label": "Search the flowsheet",
      oninput: (ev) => { STATE.query = ev.target.value; searchResults(); draw(); } });
    STATE.statusSel = el("select", { class: "fs-select", "aria-label": "Highlight a status", onchange: (ev) => setStatus(ev.target.value) },
      el("option", { value: "" }, "Highlight a status…"), ...statuses.map((s) => el("option", { value: s }, s)));
    const optionCtl = [...opts.entries()].sort().map(([o, vals]) =>
      el("label", { class: "fs-opt", title: optInfo(o).desc || "" }, el("code", {}, o),
        el("select", { class: "fs-select", onchange: (ev) => { STATE.options[o] = ev.target.value; draw(); } },
          el("option", { value: "" }, "any"), ...[...vals].sort().map((v) => el("option", { value: v }, v + (v === optInfo(o).default ? " (default)" : ""))))));
    STATE.traceBtns = el("span", { class: "fs-traces" });
    STATE.msg = el("span", { class: "fs-msg", role: "status" });
    const zoom = (f) => () => { STATE.zoom = f ? Math.min(2, Math.max(0.4, STATE.zoom * f)) : 1; draw(); };
    STATE.canvas = el("div", { class: "fs-canvas" });
    STATE.panel = el("aside", { class: "fs-panel", "aria-live": "polite" });
    STATE.tip = el("div", { class: "fs-tip", hidden: true, role: "tooltip",
      onmouseenter: () => clearTimeout(STATE.tipTimer),
      onmouseleave: () => hideTipSoon(),
      onfocusin: () => clearTimeout(STATE.tipTimer),
      onfocusout: () => hideTipSoon() });
    document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") hideTip(); });
    window.addEventListener("scroll", () => { if (!STATE.tip.hidden) hideTip(); }, { passive: true });

    fill(app, 
      el("div", { class: "fs-bar" },
        el("span", { class: "fs-searchwrap" }, search, STATE.results),
        STATE.statusSel,
        el("span", { class: "fs-zoom" }, el("button", { class: "fs-btn", title: "Zoom out", onclick: zoom(1 / 1.2) }, "−"), el("button", { class: "fs-btn", title: "Actual size", onclick: zoom(0) }, "1:1"), el("button", { class: "fs-btn", title: "Zoom in", onclick: zoom(1.2) }, "+")),
      ),
      el("div", { class: "fs-bar" }, STATE.traceBtns, STATE.msg),
      optionCtl.length ? el("details", { class: "fs-options" }, el("summary", {}, "What if I set…? (options that choose a branch)"), el("div", { class: "fs-optgrid" }, optionCtl)) : null,
      STATE.crumbs,
      el("div", { class: "fs-main" }, STATE.canvas, STATE.panel),
      legend(),
      el("p", { class: "fs-muted fs-foot" }, "Source links point at commit ", el("a", { href: `https://github.com/${STATE.data.repo}/tree/${STATE.data.commit}` }, el("code", {}, STATE.data.commit.slice(0, 10))), ", the code these docs were built from."),
    );
    document.body.appendChild(STATE.tip);
    renderTraceButtons();
    app.addEventListener("dragover", (ev) => ev.preventDefault());
    app.addEventListener("drop", (ev) => {
      ev.preventDefault();
      const f = ev.dataTransfer.files[0];
      if (f) loadReport(STATE.traces[0] ? 1 : 0, f);
    });
    document.addEventListener("click", (ev) => { if (!STATE.results.contains(ev.target) && ev.target !== search) STATE.results.hidden = true; });
    window.addEventListener("hashchange", () => { const [s, n] = readHash(); if (s !== STATE.sheet || n !== STATE.selected) go(s, n); });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") { if (STATE.selected) select(null); else if (STATE.data.sheets[STATE.sheet].parent) go(STATE.data.sheets[STATE.sheet].parent, null); }
    });
  }
  function legend() {
    const item = (cls, label) => el("span", { class: "fs-leg" }, el("span", { class: `fs-sw ${cls}` }), label);
    return el("div", { class: "fs-legend" },
      item("fs-sw-input", "input"), item("fs-sw-step", "step"), item("fs-sw-decision", "decision"), item("fs-sw-engine", "solver arm"),
      item("fs-sw-retry", "re-solve / fallback"), item("fs-sw-exit", "exit"), item("fs-sw-data", "artifact"),
      item("fs-sw-edge-retry", "loop back"), item("fs-sw-edge-fail", "on failure"),
      item("fs-sw-lit-a", "report A path"), item("fs-sw-lit-b", "report B path"), item("fs-sw-status", "can end with status"));
  }

  // ------------------------------------------------------------- start
  fetch(app.dataset.src || "flowsheet/flowsheet.json", { cache: "no-cache" })
    .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then((data) => {
      STATE.data = data;
      STATE.statusIn = statusSheets();
      buildUI();
      const [s, n] = readHash();
      go(s, n);
    })
    .catch(() => {
      fill(app, el("p", { class: "fs-msg" },
        "The flowsheet data is missing. It is generated when the docs are built: run ",
        el("code", {}, "make book"), " (or ", el("code", {}, "scripts/build-flowsheet.py"), ") rather than a bare mdbook build."));
    });
})();
