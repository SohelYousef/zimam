"""Audit generated pages, localized links and both sitemaps. Use --live after Pages deploys."""
import argparse
import csv
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urldefrag
from urllib.request import urlopen
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'docs'
BASE = 'https://sohelyousef.github.io/zimam/'
LANGS = {'ar', 'de', 'en', 'es', 'fr', 'it', 'zh-Hans'}


class Page(HTMLParser):
    def __init__(self, content):
        super().__init__()
        self.tags = []
        self.pieces = {'title': [], 'h1': [], 'script': []}
        self.field = None
        self.feed(content)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag in self.pieces:
            self.field = tag

    def handle_data(self, data):
        if self.field:
            self.pieces[self.field].append(data)

    def handle_endtag(self, tag):
        if tag == self.field:
            self.field = None

    def select(self, tag, **attrs):
        return [v for k, v in self.tags if k == tag and all(v.get(a) == b for a, b in attrs.items())]

    def one(self, tag, **attrs):
        entries = self.select(tag, **attrs)
        if len(entries) != 1:
            raise ValueError(f'Expected one {tag} {attrs}, got {len(entries)}')
        return entries[0]


def check(value, *details):
    if not value:
        raise ValueError(' '.join(map(str, details)))


def local(url):
    check(url.startswith(BASE), 'Outside site', url)
    path = (SITE / url.removeprefix(BASE)).resolve()
    check(path.is_relative_to(SITE), 'Bad path', url)
    return path / 'index.html' if url.endswith('/') else path


def verify_live(url):
    file = local(url)
    with urlopen(url, timeout=30) as r:
        check(r.status == 200 and r.geturl() == url, 'Redirect or HTTP error', url)
        check('noindex' not in r.headers.get('X-Robots-Tag', '').lower(), 'noindex', url)
        data = r.read()
    normalize = lambda b: b.replace(b'\r\n', b'\n')
    check(normalize(data) == normalize(file.read_bytes()), 'Published content differs', url)
    return url


def run(live):
    xml = ET.parse(SITE / 'sitemap.xml')
    urls = [x.text for x in xml.iter('{http://www.sitemaps.org/schemas/sitemap/0.9}loc')]
    check(urls == (SITE / 'sitemap.txt').read_text('utf-8').splitlines(), 'Sitemaps differ')
    check(len(urls) == len(set(urls)) == 3 * len(LANGS), 'Missing or repeated URLs')
    check(set(SITE.rglob('index.html')) == {local(u) for u in urls}, 'Unmapped pages')
    pages = {u: Page(local(u).read_text('utf-8')) for u in urls}
    unique = [set(), set(), set()]
    groups = {}
    graph = {}
    files = {BASE + x for x in ('sitemap.txt', 'sitemap.xml')}
    for u, page in pages.items():
        html = page.one('html')
        lang = html['lang']
        check(html['dir'] == ('rtl' if lang == 'ar' else 'ltr'), 'Direction', u)
        check(page.one('link', rel='canonical')['href'] == u, 'Canonical', u)
        check(page.one('meta', property='og:url')['content'] == u, 'Social URL', u)
        check('noindex' not in page.one('meta', name='robots')['content'], 'noindex', u)
        for tag in ('title', 'h1'):
            page.one(tag)
        values = [''.join(page.pieces[tag]).strip() for tag in ('title', 'h1')]
        values.append(page.one('meta', name='description')['content'].strip())
        for field, value in zip(unique, values):
            check(value and value not in field, 'Repeated or empty field', u, value)
            field.add(value)
        page.one('script', type='application/ld+json')
        schema = json.loads(''.join(page.pieces['script']))
        check(schema['url'] == u and schema['inLanguage'] == lang, 'Structured data', u)
        if schema['@type'] == 'WebPage':
            crumbs = schema['breadcrumb']['itemListElement']
            check(crumbs[0]['item'] == urljoin(u, '../') and crumbs[-1]['item'] == u, 'Breadcrumb', u)
            with (local(u).parent / 'trial.csv').open(encoding='utf-8-sig', newline='') as fp:
                header = next(csv.reader(fp))
                check(len(set(header)) == 10 and all(header), 'Trial columns', u)
        alternates = page.select('link', rel='alternate')
        group = {item['hreflang']: item['href'] for item in alternates}
        check(len(alternates) == 8 and group.keys() == LANGS | {'x-default'}, 'Languages', u)
        check(group[lang] == u and group['x-default'] == group['en'], 'Defaults', u)
        switch = {item['hreflang']: urljoin(u, item['href']) for item in page.select('a') if 'hreflang' in item}
        check(switch == {k: group[k] for k in LANGS}, 'Language links', u)
        groups[u] = group
        graph[u] = set()
        for name, attrs in page.tags:
            if name == 'img' and attrs.get('src', '').endswith('.png'):
                check(attrs.get('alt') and attrs.get('width') and attrs.get('height'), 'Image', u)
            for attr in ('src', 'href'):
                if attr not in attrs:
                    continue
                dest, frag = urldefrag(urljoin(u, attrs[attr]))
                if dest.startswith('https://github.com/'):
                    continue
                check(local(dest).is_file(), 'Broken link', u, dest)
                files.add(dest)
                if frag:
                    check(any(v.get('id') == frag for _, v in pages[dest].tags), 'Fragment', u, frag)
                if name == 'a' and dest in pages:
                    graph[u].add(dest)
        files.add(u)
    for u, group in groups.items():
        check(all(groups.get(v) == group for v in group.values()), 'Return hreflang', u)
    seen, pending = set(), {BASE}
    while pending:
        u = pending.pop()
        seen.add(u)
        pending.update(graph[u] - seen)
    check(seen == set(urls), 'Unreachable pages', set(urls) - seen)
    print(f'{len(pages)} pages, {len(LANGS)} languages, {len(files)} linked resources verified')
    if live:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            checked = list(pool.map(verify_live, sorted(files)))
        print(f'{len(checked)} live URLs match the generated site')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    run(parser.parse_args().live)
