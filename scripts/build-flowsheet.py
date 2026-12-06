#!/usr/bin/env python3
"""Build the solve flowsheet's data from docs/flowsheet/sheets/*.toml.

Reads every sheet, checks it against the code (each `file::symbol` anchor must
resolve, each option must be registered, each docs link must exist, each exit
must be an `ApplicationReturnStatus` variant, each trace path must be a field
the solve report documents), lays every sheet out, and writes the JSON that
`docs/src/flowsheet/flowsheet.js` draws. GitHub links are pinned to the commit
being built, so each version of the docs links to its own code.

    scripts/build-flowsheet.py                 # write docs/src/flowsheet/flowsheet.json
    scripts/build-flowsheet.py --check         # validate only; exit 1 on any error
    scripts/build-flowsheet.py --ref v0.21.0   # pin links to a ref other than HEAD
    scripts/build-flowsheet.py --lenient       # report errors but still write (site builds)

The deployed site builds with --lenient: a stale anchor there should cost one
link, never the page or the site. CI runs --check, which is strict.

See docs/flowsheet/README.md for the sheet format.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHEETS_DIR = ROOT / "docs" / "flowsheet" / "sheets"
DOCS_SRC = ROOT / "docs" / "src"
OUT = DOCS_SRC / "flowsheet" / "flowsheet.json"
REPO = "jkitchin/pounce"
TOP = "top"

KINDS = {"input", "step", "decision", "engine", "retry", "exit", "data"}
EDGE_KINDS = {"normal", "retry", "fail", "optional"}
TRACE_ROOTS = {
    "schema", "fair_metadata", "problem", "solution", "statistics", "iterations",
    "linear_solver", "second_opinion", "complementarity", "convex_fallback",
}
TRACE_RE = re.compile(
    r"^\s*([A-Za-z_][\w.]*)\s*(?:(==|!=|>=|<=|>|<|\bin\b)\s*(.+?))?\s*$"
)

# Layout, in SVG user units.
NODE_W, NODE_H = 184, 58
COL_GAP, ROW_GAP = 76, 26          # LR: between columns, between rows
RANK_GAP_TB, NODE_GAP_TB = 46, 34  # TB: between ranks, between siblings
PAD = 28


class Problems:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def warn(self, where: str, msg: str) -> None:
        self.warnings.append(f"{where}: {msg}")


# ---------------------------------------------------------------- code anchors

_DEF = r"^[ \t]*(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|const|unsafe|default)\s+|extern\s+\"[^\"]*\"\s+)*(?:fn|struct|enum|trait|const|static|type|mod|union)\s+{name}\b"
_MACRO = r"^[ \t]*macro_rules!\s*{name}\b"
_IMPL = r"^[ \t]*(?:unsafe\s+)?impl\b[^{{;]*?\b{name}\b(?:\s*<[^{{]*>)?\s*(?:where\b[^{{]*)?\{{"


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def resolve_anchor(anchor: str, cache: dict[str, str]) -> tuple[str, int | None, str | None]:
    """`path[::Sym[::method]]` -> (path, line or None for whole file, error)."""
    path, _, sym = anchor.partition("::")
    file = ROOT / path
    if not file.is_file():
        return path, None, f"no such file {path}"
    if not sym:
        return path, None, None
    if path not in cache:
        cache[path] = file.read_text(encoding="utf-8", errors="replace")
    text = cache[path]
    parts = sym.split("::")
    if len(parts) == 1:
        name = re.escape(parts[0])
        m = re.search(_DEF.format(name=name), text, re.M) or re.search(
            _MACRO.format(name=name), text, re.M
        )
        if not m:
            return path, None, f"no definition of `{parts[0]}` in {path}"
        return path, _line_of(text, m.start()), None
    if len(parts) == 2:
        ty, method = (re.escape(p) for p in parts)
        for im in re.finditer(_IMPL.format(name=ty), text, re.M):
            fm = re.compile(_DEF.format(name=method), re.M).search(text, im.end())
            if fm is None:
                continue
            # the method must sit inside this impl: no top-level item between
            gap = text[im.end():fm.start()]
            if re.search(r"^(?:pub|impl|fn|struct|enum|trait|mod)\b", gap, re.M):
                continue
            return path, _line_of(text, fm.start()), None
        return path, None, f"no `fn {parts[1]}` inside an `impl {parts[0]}` in {path}"
    return path, None, f"anchor `{anchor}` has too many `::` parts"


# ---------------------------------------------------------------- registries

def _call_extent(text: str, open_paren: int) -> str:
    """The text of a call from its `(` to the matching `)`, skipping strings."""
    depth, i, n = 0, open_paren, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[open_paren:i + 1]
        i += 1
    return text[open_paren:]


_STR = r'"((?:[^"\\]|\\.)*)"'


def option_registry() -> dict[str, dict]:
    """Registered option -> {values (None: free / numeric), desc, default}."""
    opts: dict[str, dict] = {}
    call = re.compile(r"\badd_(\w+?)_option\s*\(")
    for f in (ROOT / "crates").glob("*/src/**/*.rs"):
        text = f.read_text(encoding="utf-8", errors="replace")
        if "_option(" not in text:
            continue
        for m in call.finditer(text):
            body = _call_extent(text, m.end() - 1)
            head = re.match(r"\(\s*" + _STR + r"\s*,\s*" + _STR + r"\s*,\s*([^,]+?)\s*,", body, re.S)
            nm = re.match(r'\(\s*"([^"]+)"', body)
            if not nm:
                continue
            name, kind = nm.group(1), m.group(1)
            if kind == "bool":
                vals: set[str] | None = {"yes", "no"}
            elif kind == "string":
                lst = re.search(r"&\[(.*)\]", body, re.S)
                vals = set(re.findall(r'\(\s*"([^"]*)"\s*,', lst.group(1))) if lst else None
                if vals is not None and "*" in vals:
                    vals = None
            else:
                vals = None
            desc, default = "", ""
            if head:
                desc = head.group(2).replace('\\"', '"')
                # only string and bool options put the default third
                if kind in ("string", "bool"):
                    default = head.group(3).strip().strip('"')
                if kind == "bool":
                    default = {"true": "yes", "false": "no"}.get(default, default)
            prev = opts.get(name)
            if prev is None:
                opts[name] = {"values": vals, "desc": desc, "default": default}
            else:
                prev["values"] = None if vals is None or prev["values"] is None else prev["values"] | vals
                prev["desc"] = prev["desc"] or desc
    return opts


def option_docs(names: set[str]) -> dict[str, str]:
    """Where each option is discussed, best first: its row in options.md's
    tables, a heading in options.md that names it, a heading elsewhere that
    names it, a table row elsewhere, then any mention (options.md first).
    Links to the heading above the mention."""
    found: dict[str, tuple[int, str]] = {}
    mentions: defaultdict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    first: dict[tuple[str, str], str] = {}
    pages = sorted(DOCS_SRC.rglob("*.md"), key=lambda f: f.name != "options.md")
    for f in pages:
        page = f.relative_to(DOCS_SRC).as_posix()
        if page in ("SUMMARY.md", "flowsheet.md"):
            continue
        home = page == "options.md"
        heading, seen, in_code = "", defaultdict(int), False
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            h = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
            if h:
                base = _slug(h.group(1))
                heading = base if seen[base] == 0 else f"{base}-{seen[base]}"
                seen[base] += 1
                rank = 1 if home else 2
                for o in names:
                    if f"`{o}`" in h.group(1) and found.get(o, (9, ""))[0] > rank:
                        found[o] = (rank, f"{page}#{heading}")
                continue
            for o in names:
                if f"`{o}" not in line:
                    continue
                if line.startswith(f"| `{o}`"):
                    rank = 0 if home else 3
                elif re.search(rf"`{re.escape(o)}(?:=[^`]*)?`", line):
                    # a mention in prose: counted, ranked after the loop
                    mentions[o][page] += 1
                    first.setdefault((o, page), f"{page}#{heading}" if heading else page)
                    continue
                else:
                    continue
                if found.get(o, (9, ""))[0] > rank:
                    found[o] = (rank, f"{page}#{heading}" if heading else page)
    # no row or heading: the page that discusses it most
    for o, per_page in mentions.items():
        if o not in found:
            words = set(o.split("_"))
            page = max(per_page, key=lambda pg: (
                per_page[pg], pg == "options.md",
                bool(words & set(re.split(r"[-/.]", pg))),  # a page named for it
            ))
            found[o] = (4, first[(o, page)])
    return {o: v[1] for o, v in found.items()}


def status_variants() -> set[str]:
    text = (ROOT / "crates/pounce-nlp/src/return_codes.rs").read_text()
    m = re.search(r"pub enum ApplicationReturnStatus\s*\{(.*?)\n\}", text, re.S)
    body = re.sub(r"//.*", "", m.group(1)) if m else ""
    return set(re.findall(r"^\s*([A-Z]\w*)\s*(?:=\s*-?\d+\s*)?,", body, re.M))


def _slug(heading: str) -> str:
    # mdBook's normalize_id: alphanumerics, '_' and '-' kept, whitespace to '-'
    s = re.sub(r"<[^>]+>", "", heading)
    s = re.sub(r"`|\*\*|\*|\[|\]\([^)]*\)", "", s)
    out = []
    for ch in s.strip().lower():
        if ch.isalnum() or ch in "_-":
            out.append(ch)
        elif ch.isspace():
            out.append("-")
    return "".join(out)


def doc_anchors() -> dict[str, set[str]]:
    pages: dict[str, set[str]] = {}
    for f in DOCS_SRC.rglob("*.md"):
        rel = f.relative_to(DOCS_SRC).as_posix()
        ids: set[str] = set()
        seen: defaultdict[str, int] = defaultdict(int)
        in_code = False
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            h = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
            if not h:
                continue
            text = h.group(1)
            explicit = re.search(r"\{#([\w-]+)[^}]*\}\s*$", text)
            if explicit:
                ids.add(explicit.group(1))
                continue
            base = _slug(text)
            n = seen[base]
            ids.add(base if n == 0 else f"{base}-{n}")
            seen[base] += 1
        ids.update(re.findall(r'id="([\w-]+)"', f.read_text(errors="replace")))
        pages[rel] = ids
    return pages


def report_fields() -> set[str]:
    """Every backticked identifier the solve-report schema doc mentions."""
    text = (DOCS_SRC / "schema" / "solve-report-v1.md").read_text()
    words = set(re.findall(r"`([A-Za-z_][\w.]*)`", text))
    words |= set(re.findall(r'"([A-Za-z_]\w*)"\s*:', text))
    out: set[str] = set()
    for w in words:
        out.update(w.split("."))
    return out


# ---------------------------------------------------------------- layout

def layout(sheet: dict) -> None:
    nodes = sheet["nodes"]
    ids = [n["id"] for n in nodes]
    order = {nid: i for i, nid in enumerate(ids)}
    fwd: defaultdict[str, list[str]] = defaultdict(list)
    for e in sheet["edges"]:
        fwd[e["from"]].append(e["to"])
    # break cycles: an edge to a node on the DFS stack is a back edge
    back: set[tuple[str, str]] = set()
    state: dict[str, int] = {}

    def dfs(u: str) -> None:
        state[u] = 1
        for v in fwd[u]:
            if state.get(v) == 1:
                back.add((u, v))
            elif v not in state:
                dfs(v)
        state[u] = 2

    for nid in ids:
        if nid not in state:
            dfs(nid)
    # An edge is drawn as a loop back only when it closes a cycle. `retry`
    # styles an edge; it does not move the nodes (a fallback that hands on to
    # a later arm is a retry, but it still flows forward).
    for e in sheet["edges"]:
        e["back"] = (e["from"], e["to"]) in back
    preds: defaultdict[str, list[str]] = defaultdict(list)
    for e in sheet["edges"]:
        if not e["back"]:
            preds[e["to"]].append(e["from"])
    rank: dict[str, int] = {}

    def rk(u: str) -> int:
        if u not in rank:
            rank[u] = 0
            rank[u] = max((rk(p) + 1 for p in preds[u]), default=0)
        return rank[u]

    for n in nodes:
        rk(n["id"])
    for n in nodes:
        if "rank" in n:
            rank[n["id"]] = int(n["rank"])
    # Long edges get one invisible waypoint per rank they cross. Waypoints
    # take part in the ordering, so a long edge claims its own lane instead
    # of being drawn straight through the boxes between its ends.
    chains: dict[int, list[str]] = {}
    lpred: defaultdict[str, list[str]] = defaultdict(list)
    lsucc: defaultdict[str, list[str]] = defaultdict(list)
    is_dummy: set[str] = set()
    for k, e in enumerate(sheet["edges"]):
        if e["back"]:
            continue
        u, v = e["from"], e["to"]
        span = rank[v] - rank[u]
        prev = u
        chain = []
        for step in range(1, max(span, 1)):
            d = f"~{k}.{step}"
            rank[d] = rank[u] + step
            order[d] = order[u] + 0.5
            is_dummy.add(d)
            chain.append(d)
            lpred[d].append(prev)
            lsucc[prev].append(d)
            prev = d
        lpred[v].append(prev)
        lsucc[prev].append(v)
        chains[k] = chain
    cols: defaultdict[int, list[str]] = defaultdict(list)
    for nid in sorted(rank, key=lambda i: (rank[i], order[i])):
        cols[rank[nid]].append(nid)
    # barycentric ordering, alternating down and up sweeps
    pos = {nid: float(i) for c in cols.values() for i, nid in enumerate(c)}
    for sweep in range(8):
        down = sweep % 2 == 0
        nb = lpred if down else lsucc
        for r in (sorted(cols) if down else sorted(cols, reverse=True)):

            def key(nid: str) -> tuple[float, float]:
                ns = [pos[p] for p in nb[nid] if p in pos]
                return (sum(ns) / len(ns) if ns else pos[nid], order[nid])

            cols[r].sort(key=key)
            for i, nid in enumerate(cols[r]):
                pos[nid] = float(i)

    tb = sheet.get("direction", "TB") == "TB"
    main = (NODE_H + RANK_GAP_TB) if tb else (NODE_W + COL_GAP)  # rank pitch
    cross_node = NODE_W if tb else NODE_H                       # box across
    gap = NODE_GAP_TB if tb else ROW_GAP
    DUMMY = 18

    def extent(nid: str) -> float:
        return DUMMY if nid in is_dummy else cross_node

    widths = {r: sum(extent(n) for n in c) + gap * (len(c) - 1) for r, c in cols.items()}
    total = max(widths.values())
    centre: dict[str, tuple[float, float]] = {}  # (main, cross) of each item's centre
    by_id = {n["id"]: n for n in nodes}
    for r, col in cols.items():
        c = PAD + (total - widths[r]) / 2
        m = PAD + r * main
        for nid in col:
            w = extent(nid)
            centre[nid] = (m, c + w / 2)
            if nid in by_id:
                a, b = m, c
                x, y = (b, a) if tb else (a, b)
                by_id[nid].update(x=round(x, 1), y=round(y, 1), w=NODE_W, h=NODE_H)
            c += w + gap
    box_main = NODE_H if tb else NODE_W
    for k, chain in chains.items():
        pts = []
        for d in chain:
            m, c = centre[d]
            # a waypoint is a vertical (TB) or horizontal (LR) run the height of a box
            for mm in (m, m + box_main):
                pts.append([round(c, 1), round(mm, 1)] if tb else [round(mm, 1), round(c, 1)])
        sheet["edges"][k]["points"] = pts
    # room for the back-edge arcs: below an LR sheet, right of a TB one
    arcs = 40 + 16 * sum(1 for e in sheet["edges"] if e["back"])
    span_main = PAD + max(rank[n["id"]] for n in nodes) * main + box_main + PAD
    span_cross = PAD + total + PAD
    width, height = (span_cross + arcs, span_main) if tb else (span_main, span_cross + arcs)
    sheet["size"] = [round(width), round(height)]


# ---------------------------------------------------------------- main

def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def load_sheets(p: Problems) -> dict[str, dict]:
    sheets: dict[str, dict] = {}
    for f in sorted(SHEETS_DIR.glob("*.toml")):
        where = f"sheets/{f.name}"
        try:
            raw = tomllib.loads(f.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            p.err(where, f"TOML error: {e}")
            continue
        sid = raw.get("id")
        if sid != f.stem:
            p.err(where, f"id {sid!r} must equal the file name {f.stem!r}")
            continue
        sheets[sid] = {
            "id": sid,
            "title": raw.get("title", sid),
            "summary": raw.get("summary", "").strip(),
            "direction": raw.get("direction", "TB"),
            "nodes": raw.get("node", []),
            "edges": raw.get("edge", []),
        }
    return sheets


def build(ref: str | None, check_only: bool, lenient: bool = False) -> int:
    p = Problems()
    sheets = load_sheets(p)
    if TOP not in sheets:
        p.err("sheets", f"no {TOP}.toml: the flowsheet needs a top sheet")
    options = option_registry()
    statuses = status_variants()
    anchors = doc_anchors()
    fields = report_fields()
    files: dict[str, str] = {}
    sha = git("rev-parse", ref or "HEAD")
    blob = f"https://github.com/{REPO}/blob/{sha}/"

    for sid, sh in sheets.items():
        seen: set[str] = set()
        for n in sh["nodes"]:
            nid = n.get("id", "?")
            w = f"{sid}.{nid}"
            if nid in seen:
                p.err(w, "duplicate node id")
            seen.add(nid)
            for req in ("id", "label", "kind", "desc"):
                if not n.get(req):
                    p.err(w, f"missing `{req}`")
            if n.get("kind") not in KINDS:
                p.err(w, f"kind {n.get('kind')!r} not one of {sorted(KINDS)}")
            if len(n.get("label", "")) > 32:
                p.warn(w, f"label is {len(n['label'])} chars; it will be cramped")
            n["desc"] = " ".join(str(n.get("desc", "")).split())
            links = []
            for a in n.get("code", []):
                path, line, e = resolve_anchor(a, files)
                if e:
                    p.err(w, e)
                    continue
                sym = a.partition("::")[2]
                links.append({
                    "label": sym or path.rsplit("/", 1)[-1],
                    "path": path,
                    "line": line,
                    "url": blob + path + (f"#L{line}" if line else ""),
                })
            n["code"] = links
            docs = []
            for d in n.get("docs", []):
                page, _, frag = d.partition("#")
                if page not in anchors:
                    p.err(w, f"docs page {page} does not exist under docs/src")
                elif frag and frag not in anchors[page]:
                    p.err(w, f"no heading #{frag} in {page}")
                docs.append({"label": d, "href": page.removesuffix(".md") + ".html" + (f"#{frag}" if frag else "")})
            n["docs"] = docs
            for o in n.get("options", []):
                if o not in options:
                    p.err(w, f"option {o!r} is not registered")
            for s in n.get("exits", []):
                if s not in statuses:
                    p.err(w, f"exit {s!r} is not an ApplicationReturnStatus variant")
            if n.get("sheet") and n["sheet"] not in sheets:
                p.err(w, f"links to sheet {n['sheet']!r}, which does not exist")
            for t in n.get("trace", []):
                m = TRACE_RE.match(t)
                if not m:
                    p.err(w, f"trace {t!r} does not parse")
                    continue
                path = m.group(1).split(".")
                if path[0] not in TRACE_ROOTS:
                    p.err(w, f"trace path {m.group(1)!r} does not start at a report section")
                elif path[-1] not in fields and len(path) > 1:
                    p.err(w, f"trace field {path[-1]!r} is not in the solve-report schema doc")
                if m.group(3):
                    lit = m.group(3).replace("'", '"')
                    try:
                        json.loads(lit)
                    except json.JSONDecodeError:
                        p.err(w, f"trace literal {m.group(3)!r} is not JSON")
        for i, e in enumerate(sh["edges"]):
            w = f"{sid}.edge[{i}] {e.get('from')}->{e.get('to')}"
            for end in ("from", "to"):
                if e.get(end) not in seen:
                    p.err(w, f"`{end}` names no node in this sheet")
            e.setdefault("kind", "normal")
            if e["kind"] not in EDGE_KINDS:
                p.err(w, f"edge kind {e['kind']!r} not one of {sorted(EDGE_KINDS)}")
            if "option" in e:
                o = e["option"]
                if o not in options:
                    p.err(w, f"option {o!r} is not registered")
                elif options[o]["values"] is not None:
                    bad = [v for v in e.get("values", []) if v not in options[o]["values"]]
                    if bad:
                        p.err(w, f"{o} has no value(s) {bad}; it takes {sorted(options[o]['values'])}")
                if not e.get("values"):
                    p.err(w, "an `option` edge needs `values`")

    # every sheet reachable from the top, and a parent for the breadcrumbs
    parent: dict[str, str | None] = {TOP: None}
    q = deque([TOP])
    while q:
        s = q.popleft()
        for n in sheets.get(s, {}).get("nodes", []):
            t = n.get("sheet")
            if t and t in sheets and t not in parent:
                parent[t] = s
                q.append(t)
    for sid in sheets:
        if sid not in parent:
            p.err(f"sheets/{sid}.toml", "no node on any sheet reachable from the top links here")

    for msg in p.warnings:
        print(f"warning: {msg}", file=sys.stderr)
    for msg in p.errors:
        print(f"error: {msg}", file=sys.stderr)
    if p.errors:
        print(f"flowsheet: {len(p.errors)} error(s)", file=sys.stderr)
        if check_only or not lenient or not sheets or TOP not in sheets:
            return 1
        print("flowsheet: --lenient, writing anyway without the broken links", file=sys.stderr)
    n_nodes = sum(len(s["nodes"]) for s in sheets.values())
    if check_only:
        print(f"flowsheet: {len(sheets)} sheets, {n_nodes} nodes, all anchors resolve")
        return 0

    for sh in sheets.values():
        sh["parent"] = parent.get(sh["id"])
        layout(sh)
    used = {o for sh in sheets.values() for n in sh["nodes"] for o in n.get("options", [])}
    used |= {e["option"] for sh in sheets.values() for e in sh["edges"] if "option" in e}
    where = option_docs(used)
    opt_info = {}
    for o in sorted(used):
        d = where.get(o)
        href = None
        if d:
            page, _, frag = d.partition("#")
            href = page.removesuffix(".md") + ".html" + (f"#{frag}" if frag else "")
        info = options[o]
        opt_info[o] = {"desc": info["desc"], "default": info["default"], "href": href,
                       "values": sorted(info["values"]) if info["values"] else None}
    data = {
        "repo": REPO,
        "commit": sha,
        "ref": ref or git("rev-parse", "--abbrev-ref", "HEAD"),
        "top": TOP,
        "options": opt_info,
        "sheets": sheets,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"flowsheet: {len(sheets)} sheets, {n_nodes} nodes -> {OUT.relative_to(ROOT)} @ {sha[:10]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="validate only")
    ap.add_argument("--ref", help="git ref to pin links to (default HEAD)")
    ap.add_argument("--lenient", action="store_true", help="write the JSON even with errors")
    a = ap.parse_args()
    os.chdir(ROOT)
    return build(a.ref, a.check, a.lenient)


if __name__ == "__main__":
    sys.exit(main())
