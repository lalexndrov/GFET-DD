"""Build the static HTML documentation of GRAPHEN-DD from the page fragments in docs/src.

    python docs/build_docs.py              # schematics + figures + pages; warns about changed reports
    python docs/build_docs.py --ack        # after reviewing the pages: record the current report state
    python docs/build_docs.py --no-schem   # skip regenerating the schematic SVGs (faster)

Page fragments
--------------
Every fragment src/<page>.html starts with '<!-- title: ... -->'.  Optional second line '<!-- reports: step07 step19 -->'
names the verification reports whose *numbers* the page quotes.  Two custom tags are expanded:

* ``<fig src="reports/step07_mobility/mu_vs_field.png">caption</fig>`` - a figure of a verification report.  The
  file is copied to docs/img/reports/ at every build, so the documentation always shows the current report figure; the
  caption names the report.  The report is registered as a dependency of the page.
* ``<schem name="dos_models">caption</schem>`` - a schematic from docs/schematics.py (docs/img/schem/<name>.svg).

Report synchronisation
----------------------
The text of the pages quotes numbers from the reports.  The builder hashes each referenced report (report.md and the
used figures) and compares with docs/report_sync.json.  If a report changed since the last '--ack', the build prints
the report and the pages that depend on it: review those pages, then run the build with --ack.  The dependency table
is also written into the 'Maintaining the documentation' page.

Equations use MathJax 3 from a CDN (an internet connection is needed to render them; the text is readable without it).
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent                                   # graphen-dd/
SRC = DOCS / "src"
IMG_REP = DOCS / "img" / "reports"
SYNC = DOCS / "report_sync.json"
REPORT_ROOTS = ["reports", "studies/reports", "studies/D1_meric_gfet/reports"]

NAV = [
    ("Overview", [("index", "Introduction"), ("architecture", "Architecture and data flow"),
                  ("development", "Development history (steps 0-21)")]),
    ("Theory", [("model", "Mathematical model"), ("numerics", "Numerical methods"), ("solvers", "Nonlinear and linear solvers")]),
    ("Physical models", [("models", "Model catalogue"), ("dos", "Densities of states"), ("statistics", "Carrier statistics engine"),
                         ("electrostatics", "Dielectrics, orientation, curvature"),
                         ("mobility", "Mobility and saturation"), ("recombination", "Generation-recombination"),
                         ("contacts", "Metal contacts and electrodes"), ("junctions", "Heterojunctions (TE / TFE)"),
                         ("charge_sheets", "Charge sheets: fixed, traps, D_it, TOS")]),
    ("Workflow", [("workflow", "Geometry, meshing, runner"), ("decks", "Device deck reference"),
                  ("postprocessing", "Metrics and export")]),
    ("Quality", [("verification", "Verification and validation"), ("deviations", "Assumptions and design decisions"),
                 ("references", "References")]),
    ("Project", [("libraries", "Libraries: where and why"), ("maintenance", "Maintaining the documentation")]),
]

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} - GRAPHEN-DD</title>
<link rel="stylesheet" href="style.css">
<script>
window.MathJax = {{ tex: {{ inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']], tags: 'ams' }},
                   options: {{ skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }} }};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
</head>
<body>
<div class="layout">
<nav class="side">
<div class="brand">GRAPHEN-DD</div>
<div class="sub">Mixed-dimensional drift-diffusion TCAD for graphene transistors (isothermal, T = 300 K)</div>
{nav}
</nav>
<main>
"""
FOOT = """<footer>GRAPHEN-DD documentation, generated {date} from docs/src by docs/build_docs.py.  Figures marked
"report" are copied from the verification reports at build time; see <a href="maintenance.html">Maintaining the
documentation</a>.</footer>
</main>
</div>
</body>
</html>
"""

FIG_RE = re.compile(r'<fig\s+src="([^"]+)"\s*(?:width="(\d+)%?")?\s*>(.*?)</fig>', re.S)
SCHEM_RE = re.compile(r'<schem\s+name="([^"]+)"\s*(?:width="(\d+)%?")?\s*>(.*?)</schem>', re.S)
LEFTOVER_RE = re.compile(r"<(fig|schem)\s")                      # unexpanded custom tags = syntax error in a page
REPORTS_RE = re.compile(r"<!--\s*reports:\s*(.*?)\s*-->")
GEN_RE = re.compile(r"<!--\s*generated:\s*dependencies\s*-->")


def nav_html(active: str) -> str:
    out = []
    for group, pages in NAV:
        out.append(f"<h4>{group}</h4>")
        for slug, label in pages:
            cls = ' class="active"' if slug == active else ""
            out.append(f'<a href="{slug}.html"{cls}>{label}</a>')
    return "\n".join(out)


def report_dir_of(path: str) -> str:
    """'reports/step07_mobility/x.png' -> 'reports/step07_mobility'."""
    p = Path(path)
    return p.parent.as_posix()


def resolve_step(token: str) -> str:
    """'step07' or a report directory -> the report directory relative to graphen-dd/."""
    if "/" in token:
        return token.rstrip("/")
    for root in REPORT_ROOTS:
        hits = sorted((ROOT / root).glob(f"{token}_*"))
        if hits:
            return hits[0].relative_to(ROOT).as_posix()
    raise FileNotFoundError(f"no report directory for '{token}'")


def step_label(report_dir: str) -> str:
    m = re.search(r"step(\d+)", report_dir)
    return f"step {int(m.group(1))}" if m else report_dir


def expand(body: str, page: str, deps: dict[str, set[str]], used_figs: dict[str, set[str]], missing: list[str]) -> str:
    def fig(m):
        src, width, cap = m.group(1), m.group(2), m.group(3).strip()
        f = ROOT / src
        rdir = report_dir_of(src)
        deps.setdefault(rdir, set()).add(page)
        used_figs.setdefault(rdir, set()).add(src)
        name = src.replace("/", "__")
        if f.is_file():
            IMG_REP.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, IMG_REP / name)
        else:
            missing.append(f"{page}: {src}")
        style = f' style="max-width:{width}%"' if width else ""
        return (f'<figure class="fig"{style}><a href="img/reports/{name}"><img src="img/reports/{name}" loading="lazy" '
                f'alt="{html.escape(Path(src).stem)}"></a><figcaption>{cap} <span class="src">report '
                f'{step_label(rdir)}: <code>{html.escape(src)}</code></span></figcaption></figure>')

    def schem(m):
        name, width, cap = m.group(1), m.group(2), m.group(3).strip()
        if not (DOCS / "img" / "schem" / f"{name}.svg").is_file():
            missing.append(f"{page}: schematic {name}")
        style = f' style="max-width:{width}%"' if width else ""
        return (f'<figure class="fig schem"{style}><a href="img/schem/{name}.svg"><img src="img/schem/{name}.svg" '
                f'loading="lazy" alt="{name}"></a><figcaption><span class="tag">schematic</span> {cap}</figcaption>'
                f'</figure>')

    m = REPORTS_RE.search(body)
    if m:
        for tok in m.group(1).split():
            deps.setdefault(resolve_step(tok), set()).add(page)
        body = body[:m.start()] + body[m.end():]
    body = SCHEM_RE.sub(schem, FIG_RE.sub(fig, body))
    for m in LEFTOVER_RE.finditer(body):
        missing.append(f"{page}: unparsed <{m.group(1)}> tag near '{body[m.start():m.start() + 70]}'")
    return body


def report_hash(rdir: str, figs: set[str]) -> str:
    h = hashlib.sha256()
    for f in [ROOT / rdir / "report.md"] + [ROOT / s for s in sorted(figs)]:
        h.update(f.name.encode())
        h.update(f.read_bytes() if f.is_file() else b"<missing>")
    return h.hexdigest()[:16]


def dependency_table(deps, titles) -> str:
    rows = ["<table><tr><th>Report</th><th>Pages that quote it or show its figures</th></tr>"]
    for rdir in sorted(deps, key=lambda r: int(re.search(r"step(\d+)", r).group(1)) if "step" in r else 99):
        pages = ", ".join(f'<a href="{p}.html">{html.escape(titles.get(p, p))}</a>' for p in sorted(deps[rdir]))
        rows.append(f"<tr><td><code>{rdir}/</code></td><td>{pages}</td></tr>")
    rows.append("</table>")
    return "\n".join(rows)


def build(ack: bool = False, schem: bool = True) -> list[Path]:
    if schem:
        sys.path.insert(0, str(DOCS))
        import schematics

        schematics.build()
    if IMG_REP.exists():
        shutil.rmtree(IMG_REP)                   # only figures still referenced survive
    deps: dict[str, set[str]] = {}
    used: dict[str, set[str]] = {}
    missing: list[str] = []
    pages = {}
    for src in sorted(SRC.glob("*.html")):
        text = src.read_text(encoding="utf-8")
        m = re.match(r"<!--\s*title:\s*(.*?)\s*-->\s*\n", text)
        title = m.group(1) if m else src.stem
        body = text[m.end():] if m else text
        pages[src.stem] = (title, expand(body, src.stem, deps, used, missing))
    titles = {k: v[0] for k, v in pages.items()}
    written = []
    for slug, (title, body) in pages.items():
        body = GEN_RE.sub(lambda _: dependency_table(deps, titles), body)
        out = DOCS / f"{slug}.html"
        page = HEAD.format(title=title, nav=nav_html(slug)) + body + FOOT.format(date=date.today().isoformat())
        out.write_bytes(page.encode("utf-8"))
        written.append(out)
    # report synchronisation
    state = {r: report_hash(r, used.get(r, set())) for r in deps}
    old = json.loads(SYNC.read_text(encoding="utf-8")) if SYNC.is_file() else {}
    changed = [r for r in state if old.get(r) != state[r]]
    if missing:
        print("MISSING figures:\n  " + "\n  ".join(missing))
    if changed and not ack:
        print("REVIEW NEEDED - these reports changed since the last 'build_docs.py --ack':")
        for r in sorted(changed):
            print(f"  {r}/  ->  pages: {', '.join(sorted(deps[r]))}")
        print("Check the numbers quoted on those pages, then run: python docs/build_docs.py --ack")
    if ack:
        SYNC.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
        print(f"report state recorded for {len(state)} reports ({SYNC.name})")
    return written


if __name__ == "__main__":
    for p in build(ack="--ack" in sys.argv, schem="--no-schem" not in sys.argv):
        print("wrote", p.relative_to(ROOT))
