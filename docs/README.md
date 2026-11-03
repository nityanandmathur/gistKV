# Documentation

This is a static site. Serve `docs/` as the GitHub Pages root. It requires no
framework, package install, remote font, CDN, or client-side content fetch.

- `index.html`: self-contained project guide and source map.
- `algorithms.html`: methods, implemented equations, and training details.
- `results.html`: current consolidated experiment record.
- `print.html`: all three chapters as one continuous reading edition.
- `p0_audit.html`, `p1_results.html`, `p2_gist.html`, `serving.html`: historical
  phase reports with their original sections, tables, and figures retained.
- `proposal.html`: the previous homepage, clearly labeled as a historical proposal.
- `publication.html`: target venue, reviewer risks, and the plan of next experiments and optimizations.
- `experiments.html`: every P5 GPU experiment (commands, resources, pass criteria). Generated from
  `gistkv/experiments/experiments.yaml` by `python3 docs/build_experiments.py` — edit the YAML, not the page.
- `assets/docs.css`: shared responsive and print styles.
- `assets/docs.js`: progressive enhancements for printing, section navigation,
  and the illustrative cache-length control. The document works without it.

After editing any main chapter, regenerate the reading edition:

```sh
python3 docs/build_print.py
```

Preview from the repository root:

```sh
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs
```

Open `http://127.0.0.1:8765/`. The existing `results.html` and `algorithms.html`
URLs are preserved. Links and assets are relative so GitHub Pages subpaths work.

Use the print button or the browser Print command. `@media print` removes
navigation and controls, permits table pagination with repeated headings,
keeps figure captions with figures, wraps code, and uses monochrome-readable
labels. The reading edition starts each chapter on a new page. Test A4 and
US Letter with and without background graphics when changing layouts.

## Evidence conventions

The main chapters summarize research at commit `a15afc4`; source links pin the
full commit. Editing the presentation does not imply rerunning the experiments.
Keep sample counts, workload, precision, and metric definitions beside numbers.
Distinguish measured admission from latency-qualified concurrency and memory
geometry; distinguish teacher-forced reconstruction from free-running WER.
Historical reports preserve their chronology and stronger original interpretations;
the consolidated results explain the current limits of those claims.
