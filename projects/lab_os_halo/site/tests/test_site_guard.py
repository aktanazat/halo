"""Guard portable site inputs and the legacy updater boundary.

All instruments, data and replays are simulated. No real hardware was used.
"""

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

SITE = Path(__file__).resolve().parents[1]
WEB = SITE / 'web'
PAGES = {'index', 'method', 'results', 'demos', 'live', 'writeup', 'm2d', 'reproduce', 'team'}
SIMULATION = 'All instruments, data and replays are simulated. No real hardware was used.'
SPACE = 'https://labos-halo-lab-os.static.hf.space/'


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.links = []
        self.ids = set()
        self.modules = []
        self.feed(html)

    def handle_starttag(self, tag, pairs):
        attrs = dict(pairs)
        if 'id' in attrs:
            self.ids.add(attrs['id'])
        if tag == 'script' and attrs.get('type') == 'module' and 'src' in attrs:
            self.modules.append(attrs['src'])
        self.links.extend(attrs[name] for name in ('href', 'src') if name in attrs)


def test_legacy_updater_boundary():
    legacy = (SITE / 'index.html').read_text(encoding='utf-8')
    begin, end = '<!-- results:begin -->', '<!-- results:end -->'
    assert (legacy.count(begin), legacy.count(end)) == (1, 1)
    assert legacy.index(begin) < legacy.index(end)
    for name in ('data-bars', 'data-dots'):
        rows = re.search(rf"{name}='([^']+)'", legacy)
        assert rows and json.loads(rows.group(1))
    assert SPACE in Page(legacy).links


def test_portable_site_routes_and_assets():
    assert {file.stem for file in WEB.glob('*.html')} == PAGES
    assert set(re.findall(r"\b(\w+): '\1\.html'", (WEB / 'vite.config.js').read_text(encoding='utf-8'))) == PAGES
    pages = {}
    for slug in PAGES:
        html = (WEB / f'{slug}.html').read_text(encoding='utf-8')
        assert SIMULATION in html, slug
        page = pages[slug] = Page(html)
        entry = f'/src/entries/{slug}.js'
        assert page.modules == [entry], slug
        assert (WEB / entry.lstrip('/')).is_file(), slug
        assert {f'./{target}.html' for target in PAGES} <= set(page.links), slug
    for slug, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            dest = url.path.removeprefix('./').lstrip('/')
            assert not dest or (WEB / dest).is_file() or (WEB / 'public' / dest).is_file(), (slug, link)
            if url.fragment and dest.endswith('.html'):
                assert url.fragment in pages[Path(dest).stem].ids, (slug, link)
            elif url.fragment and not dest:
                assert url.fragment in page.ids, (slug, link)


def test_demo_evidence_hashes():
    root = WEB / 'public' / 'evidence'
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['disclosure'] == SIMULATION
    files = {item['file']: item['sha256'] for item in manifest['assets']}
    assert files.keys() == {file.name for file in root.iterdir()} - {'manifest.json'}
    for name, digest in files.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
