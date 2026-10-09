#!/usr/bin/env python3
"""Regenerate the static reading edition after editing any of the three chapters.

Run: python3 docs/build_print.py
No build step, Python, or JavaScript is needed to serve the generated site.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
CHAPTERS = [('index.html', 'guide', 'Guide'),
            ('algorithms.html', 'methods', 'Methods'),
            ('results.html', 'results', 'Results')]
PREFIXES = {name: prefix for name, prefix, _ in CHAPTERS}


def chapter_content(filename, prefix):
    page = (ROOT / filename).read_text()
    content = re.search(r'<main id="main">(.*?)</main>', page, re.S).group(1)
    content = re.sub(r'<details class="mobile-contents">.*?</details>', '', content, flags=re.S)
    content = re.sub(r'<div class="reading-links">.*?</div>', '', content, flags=re.S)
    content = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{prefix}-{m[1]}"', content)
    # Keep SVG arrowheads, masks, and other local paint references attached to
    # their definitions when several chapters share a single document.
    content = re.sub(r'url\(#([^\)]+)\)', lambda m: f'url(#{prefix}-{m[1]})', content)
    for attribute in ('for', 'aria-labelledby', 'aria-describedby'):
        content = re.sub(rf'\b{attribute}="([^"]+)"',
                         lambda m: f'{attribute}="' + ' '.join(f'{prefix}-{i}' for i in m[1].split()) + '"', content)

    def rewrite_link(match):
        target = match[1]
        if target.startswith('#'):
            return f'href="#{prefix}-{target[1:]}"'
        name, _, fragment = target.partition('#')
        if name in PREFIXES:
            anchor = PREFIXES[name] + (f'-{fragment}' if fragment else '')
            return f'href="#{anchor}"'
        return match[0]

    content = re.sub(r'href="([^"]+)"', rewrite_link, content)
    # One document title, chapter headings, section headings, then subheadings.
    content = re.sub(r'<(/?)h([123])>', lambda m: f'<{m[1]}h{int(m[2])+1}>', content)
    return f'<article class="book-chapter" id="{prefix}">{content}</article>'


def build():
    base = (ROOT / 'index.html').read_text()
    base = re.sub(r'<title>.*?</title>', '<title>Complete reading edition · GistKV</title>', base)
    base = base.replace('body class=""', 'body class="book"')
    base = base.replace(' aria-current="page"', '')
    base = re.sub(r'<aside class="toc".*?</aside>', '', base, flags=re.S)
    front = '''<header class="article-header"><h1>GistKV<br>Complete reading edition</h1>
<p class="lede">The guide, methods, and results in one continuous document.</p>
<div class="meta"><span>Repository snapshot · a15afc4</span><span>Research record · July 2026</span></div></header>
<p>This edition includes the complete three main chapters, their equations, tables, diagrams, limitations, and source references. The historical phase reports remain separate appendices on the site.</p>
<p class="screen-only">Use “Print this page” or your browser’s Print command to print or save as PDF. The print layout removes navigation, preserves all results, and starts each chapter on a new page. Both A4 and US Letter paper are supported.</p>
<ol class="book-navigation"><li><a href="#guide">Guide — architecture, findings, and reproduction</a></li><li><a href="#methods">Methods — cache updates, equations, and training</a></li><li><a href="#results">Results — quality, serving, ablations, and limits</a></li></ol>
<p class="print-source">Source repository: https://github.com/nityanandmathur/gistKV<br>Website: https://nityanandmathur.com/gistKV/</p>'''
    content = front + ''.join(chapter_content(name, prefix) for name, prefix, _ in CHAPTERS)
    base = re.sub(r'<main id="main">.*?</main>', lambda _: f'<main id="main">{content}</main>', base, flags=re.S)
    base = re.sub(r'<meta name="description" content="[^"]*">', '<meta name="description" content="The complete GistKV guide, methods, and results, ready to read or print as one document.">', base)
    (ROOT / 'print.html').write_text(base)
    print('Updated docs/print.html from all three chapters.')


if __name__ == '__main__':
    build()
