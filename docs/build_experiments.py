"""Render gistkv/experiments/experiments.yaml -> docs/experiments.html (GitHub Pages).

The registry is the single source of truth; regenerate after editing it:
    python3 docs/build_experiments.py
"""
import html
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gistkv.experiments import registry  # noqa: E402

OUT = ROOT / "docs" / "experiments.html"
E = html.escape


def head(title, toc):
    items = "".join(f'<li><a href="#{a}">{E(t)}</a>\n</li>\n' for a, t in toc)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="author" content="Nityanand Mathur">
<meta name="description" content="Every GPU experiment for the GistKV VoxCPM2 paper: purpose, exact commands, resources, outputs and pre-registered pass criteria.">
<meta name="color-scheme" content="light"><title>{E(title)} · GistKV</title>
<link rel="icon" href="assets/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="assets/docs.css">
<script defer src="assets/docs.js">
</script>
</head>
<body class=""><a class="skip" href="#main">Skip to content</a>
<header class="site-header">
<div class="header-inner">
<div class="site-identity"><a class="brand" href="index.html" aria-label="GistKV home">Gist<span>KV</span></a><span class="site-author">Nityanand Mathur</span></div>
<nav class="primary-nav" aria-label="Main navigation"><a href="index.html">Guide</a><a href="algorithms.html">Methods</a><a href="results.html">Results</a>
</nav>
<div class="header-actions"><button class="print-button" data-print hidden><svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M5 7V2h10v5M5 14H2V7h16v7h-3M5 11h10v7H5z" stroke="currentColor" stroke-width="1.4"/><path d="M14 9h2" stroke="currentColor"/></svg>Print this page</button>
</div>
</div>
</header>
<div class="layout">
<aside class="toc" aria-label="Table of contents">
<p class="toc-label">On this page</p>
<ol>
{items}</ol>
<div class="toc-extra"><a href="publication.html">Publication plan</a><small>Generated from<br>gistkv/experiments/experiments.yaml</small>
</div>
</aside>
<main id="main">
<details class="mobile-contents">
<summary>On this page</summary>
<ol>
{items}</ol>
</details>
"""


def table(headers, rows, caption):
    th = "".join(f'<th scope="col">{E(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>\n" for r in rows)
    return (f'<div class="table-wrap">\n<table>\n<caption>{E(caption)}</caption>\n<thead>\n<tr>{th}</tr>\n</thead>\n'
            f"<tbody>\n{body}</tbody>\n</table>\n</div>\n")


def step_html(step):
    if "run" in step:
        return f"<pre><code>{E(step['run'])}</code></pre>\n"
    kind = "grid" if "grid" in step else "per_arm"
    s = step[kind]
    what = ("for each arm, one shard per GPU, all shards in parallel" if kind == "grid"
            else "one job per server arm, one GPU each, in parallel")
    arms = ", ".join(f"<code>{E(a)}</code>" for a in s["arms"])
    return f"<p><em>{what}</em> — arms: {arms}</p>\n<pre><code>{E(s['run'])}</code></pre>\n"


def build():
    reg = registry.load()
    probs = registry.validate(reg)
    if probs:
        raise SystemExit("registry invalid:\n" + "\n".join(probs))
    exps = reg["experiments"]
    toc = [("overview", "Overview"), ("arms", "Arms")] + [(e["id"].lower(), f"{e['id']} · {e['title']}") for e in exps]
    out = [head("GPU experiments", toc)]
    out.append("""<header class="article-header">
<h1>GPU experiments</h1>
<p class="lede">Every run the VoxCPM2 paper needs, with the exact command, the hardware, what it writes and the pre-registered pass criterion. All code and tests are in the repository; nothing on this page has been run yet.</p>
<div class="meta"><span>Experiment registry</span><span>VoxCPM2</span><span>Generated page</span>
</div>
</header>
""")
    total = registry.total_gpu_hours(reg)
    out.append(f"""<div class="abstract">
<p><strong>{len(exps)} experiments, about {total:g} GPU-hours in total (estimate).</strong> Run them with <code>python gistkv/scripts/run_experiment.py run &lt;id&gt; --ngpu 8</code>. The runner checks dependencies, assigns GPUs, logs every job and stops on the first failure.</p>
<p>Estimates assume the measured P4 rate for the plain PyTorch path (uncompiled, RTF ≈ 0.5) on ~4-minute items: ~140 s per generation including scoring. Metric definitions and pass bands live in <code>EVALS.md</code> §“P5 statistics”.</p>
</div>
""")
    rows = [[f'<a href="#{e["id"].lower()}">{E(e["id"])}</a>', E(e["title"]), E(", ".join(e["needs"]) or "—"),
             E(str(e["resources"]["gpu"])), f'<span class="num">{e["resources"]["est_gpu_hours"]:g}</span>'] for e in exps]
    out.append('<section id="overview">\n<div class="section-label">Overview</div>\n<h2>Run order and cost</h2>\n'
               + table(["ID", "Experiment", "Needs", "Hardware", "Est. GPU-h"], rows, "Experiments in dependency order")
               + "<p>Critical path for the 9 February 2027 deadline: E0 → E1 → E2 and E3 in parallel → E4 (decision gate, 14 December) → E6, E7 → E9. E3b, E5 and E8 are supporting results.</p>\n</section>\n")
    arm_rows = [[f"<code>{E(t)}</code>", f"<code>{E(str(a['kwargs']))}</code>", E(a.get("extra", ""))] for t, a in reg["arms"].items()]
    srv_rows = [[f"<code>{E(t)}</code>", f"<code>{E(str(a['env']) or '{}')}</code>"] for t, a in reg["server_arms"].items()]
    out.append('<section id="arms">\n<div class="section-label">Arms</div>\n<h2>What each arm runs</h2>\n'
               + table(["Arm", "GistKVModel kwargs", "Extra flags"], arm_rows, "Quality arms (plain PyTorch VoxCPM2 path)")
               + table(["Server arm", "Environment"], srv_rows, "Server arms (nanovllm)") + "</section>\n")
    for e in exps:
        r = e["resources"]
        res = ", ".join(f"{E(k)}: {E(str(v))}" for k, v in r.items())
        out.append(f'<section id="{e["id"].lower()}">\n<div class="section-label">{E(e["id"])}</div>\n<h2>{E(e["title"])}</h2>\n'
                   f"<p>{E(e['why'])}</p>\n<p><strong>Needs:</strong> {E(', '.join(e['needs']) or 'nothing')} · "
                   f"<strong>Resources:</strong> {res}</p>\n"
                   + "".join(step_html(s) for s in e["steps"])
                   + f"<p><strong>Writes:</strong> {E(', '.join(map(str, e['outputs'])))}</p>\n"
                   f'<aside class="note"><strong>Pass.</strong> {E(e["pass"])}</aside>\n'
                   f"<p><strong>If it fails:</strong> {E(e['on_fail'])}</p>\n</section>\n")
    out.append("""</main>
</div>
<footer class="site-footer"><span>GistKV · Research documentation<br>Generated from the experiment registry</span>
<nav aria-label="Footer navigation"><a href="publication.html">Publication plan</a><a href="https://github.com/nityanandmathur/gistKV">Repository</a><a href="#main">Back to top</a>
</nav>
</footer>
</body>
</html>
""")
    OUT.write_text("".join(out))
    return OUT


if __name__ == "__main__":
    print(f"wrote {build()}")
