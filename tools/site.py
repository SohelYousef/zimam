"""Build the static multilingual site and matching repository guides with Python 3."""
import csv
import json
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parents[1]
site = root / 'docs'
web = 'https://sohelyousef.github.io/zimam/'
repo = 'https://github.com/SohelYousef/zimam'
release = repo + '/releases/tag/v2.2.1'
installer = repo + '/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe'
windows = json.loads((root / 'tools/windows.json').read_text('utf-8'))
issues = repo + '/issues/new?template=pilot.yml'
topics = json.loads((root / 'tools/topics.json').read_text('utf-8'))
athar = json.loads((root / 'tools/athar.json').read_text('utf-8'))
locales = json.loads((root / 'tools/locales.json').read_text('utf-8'))
rows = list(csv.DictReader((site / 'results/summary.csv').open(encoding='utf-8-sig')))
assert len(rows) == 13
setup = r"""git clone --branch v2.2.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw"""
milestones = ['v1','S02 → S03','S04','S05','S06 → S07','S08','S09','S10','S11','S12','S13']
members = [('Sohel Yousef','SohelYousef'),('Soliman Soliman','solimansolimanss'),('Eng. Yosef Soliman','drwatson99')]
def path(k):
    return '' if k == 'en' else k + '/'
def lang(k):
    return 'zh-Hans' if k == 'zh' else k
def put(f,text):
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(text.rstrip()+'\n',encoding='utf-8',newline='\n')
def profiles(lines):
    founder, principal, fields = lines[26:29]
    legal, research = lines[21:23]
    return [(founder, principal, fields), (legal, research), (research,)]


def profile(i, roles, *, markdown=False):
    name, handle = members[i]
    url = f'https://github.com/{handle}'
    if markdown:
        return '<br>\n'.join([f'**[{name}]({url})**', *roles[i]])
    details = '<br>'.join(escape(role) for role in roles[i])
    return f'<a href="{url}"><bdi>{name}</bdi></a><p>{details}</p>'


def person(i, roles):
    name, handle = members[i]
    titles = roles[i][:2] if i == 0 else roles[i]
    data = {'@type': 'Person', 'name': name, 'url': 'https://github.com/' + handle,
            'jobTitle': list(titles)}
    if i == 0:
        data['knowsAbout'] = roles[i][2]
    return data


def fig(model, caption, topic):
    alt = escape(topics[key][topic]['alt'])
    file = prefix + 'images/' + model + '-' + key + '.png'
    title = 'Sadeem S13' if model=='sadeem' else 'Yamm Y11'
    loading = 'fetchpriority="high"' if model=='sadeem' else 'loading="lazy"'
    return f'<figure><a href="{file}"><img width="{1360 if model == "yamm" else 1450}" height="{800 if model == "yamm" else 900}" {loading} src="{file}" alt="{alt}"></a><figcaption class="line"><bdi>{title} · {caption}</bdi><a href="{file}">{u[6]} ↗</a></figcaption></figure>'


def route(code, topic=None):
    if not topic:
        return path(code)
    return path(code) + topics[code][topic]['slug'] + '/'


def url(code, topic=None):
    return web + route(code, topic)


def asset_prefix(key, topic=None):
    depth = route(key, topic).count('/')
    return '../' * depth or './'


def start_page(key, topic, title, description, photo, alt, schema):
    prefix = asset_prefix(key, topic)
    canonical = url(key, topic)
    direction = 'rtl' if key == 'ar' else 'ltr'
    alternates = '\n'.join(
        f'<link rel="alternate" hreflang="{lang(k)}" href="{url(k, topic)}">' for k in locales)
    nav = []
    for k, source in locales.items():
        current = ' aria-current="page"' if k == key else ''
        name = escape(source.splitlines()[0])
        nav.append(f'<a lang="{lang(k)}" hreflang="{lang(k)}" href="{prefix}{route(k, topic)}"{current}>{name}</a>')
    title = escape(title + ' | ZIMAM')
    desc = escape(description)
    schema_json = json.dumps(schema, ensure_ascii=False).replace('<', '\\u003c')
    return f"""<!doctype html>
<html lang="{lang(key)}" dir="{direction}">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<meta name="author" content="Sohel Yousef">
<meta name="theme-color" content="#0a100f">
<meta name="robots" content="max-image-preview:large">
<link rel="canonical" href="{canonical}">
{alternates}
<link rel="alternate" hreflang="x-default" href="{url('en', topic)}">
<link rel="icon" href="{prefix}mark.svg" type="image/svg+xml">
<link rel="stylesheet" href="{prefix}site.css">
<meta property="og:type" content="website"><meta property="og:site_name" content="ZIMAM">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:image" content="{photo}"><meta property="og:image:alt" content="{escape(alt)}">
<meta property="og:url" content="{canonical}">
<meta name="twitter:card" content="summary_large_image">
<script type="application/ld+json">{schema_json}</script>
</head>
<body>
<header><a class="logo" dir="ltr" href="{prefix}{path(key)}"><img width="39" height="36" src="{prefix}mark.svg" alt=""> ZIMAM</a>
<nav dir="ltr">{''.join(nav)}</nav></header>"""


def topic_link(key, topic, href):
    title = escape(topics[key][topic]['link'])
    return f'<a class="topic-link {topic}" href="{href}"><span>{title}</span><span aria-hidden="true">→</span></a>'


def comparison(topic):
    versions = counts[topic]
    maximum = next(int(r['gaps']) for r in recovery if r['subset'] == 'all') if topic == 'water' else max(n for _, n in versions)
    return ''.join(f'<div class="bar" dir="ltr"><span>{name}</span>'
                   f'<span class="scale" aria-hidden="true"><i style="width:{count / maximum * 100:.2f}%"></i></span>'
                   f'<strong>{count}</strong></div>' for name, count in versions)


def write_topic(key, topic, labels, ui, roles):
    copy = topics[key]
    raw = copy[topic]
    t = {name: escape(value) for name, value in raw.items()}
    common = {name: escape(copy[name]) for name in ('trial', 'worksheet', 'method', 'contact')}
    fire = topic == 'fire'
    model, version = ('sadeem', 'Sadeem S13') if fire else ('yamm', 'Yamm Y11')
    other = 'water' if fire else 'fire'
    directory = site / route(key, topic)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = asset_prefix(key, topic)
    canonical = url(key, topic)
    img = f'images/{model}-{key}.png'
    photo = web + img
    result = 'all-versions.csv' if fire else 'yamm-recovery.csv'
    alt = raw['alt']
    dimensions = 'width="1450" height="900"' if fire else 'width="1360" height="800"'
    schema = {
        '@context': 'https://schema.org', '@type': 'WebPage', 'url': canonical,
        'name': raw['heading'], 'description': raw['intro'], 'inLanguage': lang(key),
        'image': photo, 'author': person(0, roles),
        'isPartOf': {'@type': 'WebSite', 'name': 'ZIMAM', 'url': web},
        'breadcrumb': {'@type': 'BreadcrumbList', 'itemListElement': [
            {'@type': 'ListItem', 'position': 1, 'name': 'ZIMAM', 'item': url(key)},
            {'@type': 'ListItem', 'position': 2, 'name': raw['link'], 'item': canonical}
        ]}
    }
    page = start_page(key, topic, raw['title'], raw['intro'], photo, alt, schema)
    with (directory / 'trial.csv').open('w', encoding='utf-8-sig', newline='') as fp:
        csv.writer(fp, lineterminator='\n').writerow(raw['columns'].split('|'))
    steps_html = ''.join(f'<li>{t["step"+str(i)]}</li>' for i in range(1, 4))
    page += f"""
<main class="topic {topic}">
<div class="crumb"><a href="../">ZIMAM</a> <span aria-hidden="true">/</span> {t['link']}</div>
<div class="hero">
<div><span class="tag"><bdi>{version}</bdi>　/　{ui[4]}</span>
<h1>{t['heading']}</h1><p>{t['intro']}</p>
<div class="actions"><a class="main" href="#trial">{common['trial']}</a><a href="#evidence">{ui[8]}</a></div>
<a href="../#install">{labels[17]} →</a></div>
<figure><a href="{prefix}{img}"><img {dimensions} fetchpriority="high" src="{prefix}{img}" alt="{t['alt']}"></a>
<figcaption class="line"><bdi>{version} · {t['link']}</bdi><a href="{prefix}{img}">{ui[6]} ↗</a></figcaption></figure>
</div>
<section class="two" id="evidence">
<div><h2>{t['question']}</h2><p>{t['answer']}</p><aside>{t['limit']}</aside>
<h3>{t['compatibility']}</h3><p>{t['deployment']}</p></div>
<div class="chart"><h2>{t['measure']}</h2>{comparison(topic)}
<p>{t['evidence']}</p>
<div class="links"><a href="{prefix}results/{result}" download>{ui[1]} · CSV</a>
<a href="{repo}/blob/main/RESEARCH.md">{common['method']} ↗</a></div></div>
</section>
<section class="two" id="trial">
<div><span class="tag"><bdi>{version}</bdi></span><h2>{common['trial']}</h2>
<ol>{steps_html}</ol><div class="actions"><a class="main" download="ZIMAM-{model}-{key}.csv" href="trial.csv">{common['worksheet']} · CSV ↓</a></div></div>
<div class="pilot"><h2>{labels[4]}</h2><p>{labels[23]}</p>
<div class="actions"><a href="{issues}">{common['contact']} ↗</a></div>
<a href="../#team">{labels[19]} · Sohel Yousef</a>
{topic_link(key, other, '../' + copy[other]['slug'] + '/')}</div>
</section>
</main><footer><bdi>© 2026 Sohel Yousef · ZIMAM</bdi><a href="../">{labels[1]}</a>
<a href="{release}">{ui[10]}</a></footer>
</body></html>"""
    put(directory / 'index.html', page)


with (site / 'results/yamm-recovery.csv').open(encoding='utf-8-sig') as fp:
    recovery = list(csv.DictReader(fp))
counts = {
    'fire': [(r['version'], int(r['alerts'])) for r in rows if r['version'] in ('S12', 'S13')],
    'water': [(r['version'], int(r['same_id'])) for r in recovery if r['subset'] == 'all'],
}

for key,source in locales.items():
    raw=source.splitlines()
    download, desktop_info, developer_setup = map(escape, windows[key])
    land=[escape(v) for v in athar[key]]
    t=[escape(line) for line in raw]
    assert len(t)==29
    u=t[24].split('|')
    names=t[16].split('|')
    prefix = asset_prefix(key)
    canonical = url(key)
    choices = topics[key]
    fire_link = topic_link(key, 'fire', choices['fire']['slug'] + '/')
    water_link = topic_link(key, 'water', choices['water']['slug'] + '/')
    steps=list(zip(milestones,t[25].split('|'),strict=True))
    data=[[r[x] for x in ('version','old_positive','negative_alerts','any_clip','alerts')] for r in rows]
    table=''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in data)
    story=''.join(f'<li><bdi><strong>{a}</strong></bdi> · {b}</li>' for a,b in steps)
    headers=''.join(f'<th scope="col">{h}</th>' for h in names)
    sounds=''.join(f'<a dir="ltr" href="{prefix}audio/alert-{n}.wav">▷ {n}%</a>' for n in (25,55,78,95))
    photo=web+'images/sadeem-'+key+'.png'
    roles = profiles(raw)
    schema={'@context':'https://schema.org','@type':'SoftwareSourceCode','name':'ZIMAM','version':'2.2.1','url':canonical,'codeRepository':repo,'description':raw[2],'image':photo,'inLanguage':lang(key),'programmingLanguage':'Python','author':person(0, roles),'contributor':[person(i, roles) for i in (1, 2)]}
    page = start_page(key, None, choices['title'], raw[2], photo, choices['fire']['alt'], schema)
    page += f"""
<main class="lang-home">
<div class="hero"><div><span class="tag"><bdi>V2.2.1</bdi>　/　{u[4]}</span>
<h1>{t[1]}</h1><p>{t[2]}</p>
<div class="topic-menu">{fire_link}{water_link}</div>
<div class="actions"><a class="main" href="{installer}">{download} · EXE ↓</a><a href="{release}">{t[3]} ↗</a><a href="{issues}">{t[4]}</a></div>
<nav><a href="#install">{u[7]}</a><a href="#results">{u[8]}</a><a href="#team">{u[9]}</a></nav>
</div>{fig('sadeem',t[5],'fire')}</div>
<section class="two"><div><span class="tag" dir="ltr">01　/　SADEEM S13</span><h2>{t[5]}</h2><p>{t[6]}</p>{fire_link}</div>
<div><h3>{t[9]}</h3><p>{t[10]}</p><p>{t[11]}</p><div class="audio"><strong>{u[2]}</strong>{sounds}</div></div></section>
<section class="unit">{fig('yamm',t[7],'water')}<div><span class="tag water" dir="ltr">02　/　YAMM Y11</span><h2>{t[7]}</h2><p>{t[8]}</p><a dir="ltr" href="{prefix}results/yamm-y11.csv" download>Yamm V1 → Y11 · CSV</a>{water_link}</div></section>
<section class="unit" id="athar"><figure><a href="{prefix}images/athar-{key}.png"><img width="1380" height="820" loading="lazy" src="{prefix}images/athar-{key}.png" alt="{land[4]}"></a><figcaption>{land[4]}</figcaption></figure>
<div><span class="tag" dir="ltr">03　/　ATHAR A02</span><h2>{land[0]}</h2><p>{land[1]}</p><p>{land[2]}</p><a href="{prefix}results/athar-a02.csv" download>{land[6]} · CSV</a><p>{land[3]}</p><a href="{repo}/blob/v2.2.0/SECURITY.md">{land[5]}</a></div></section>
<section id="results"><span class="tag" dir="ltr">04　/　V1 → S13</span>
<div class="two"><div><h2>{t[12]}</h2><p>{t[13]}</p><p>{t[14]}</p></div>
<div class="chart"><p>{u[5]} · 50</p><div dir="ltr" class="bar">S12<i style="width:100%"></i>73</div><div dir="ltr" class="bar">S13<i style="width:57.53%"></i>42</div>
<b dir="ltr">−42.5%</b><br><a href="{prefix}results/all-versions.csv" download>{u[1]} · CSV</a></div></div>
<aside>{t[15]}</aside>
<div class="table"><table><thead><tr>{headers}</tr></thead><tbody>{table}</tbody></table></div>
<details open><summary>{u[10]}</summary><ul>{story}</ul></details></section>
<section class="two" id="install"><div><h2>{t[17]}</h2><p>{desktop_info}</p><div class="actions"><a class="main" href="{installer}">{download} · EXE ↓</a></div><p>{developer_setup}</p><p>{t[18]}</p><a href="{repo}">{u[3]} · GitHub ↗</a></div>
<pre dir="ltr"><code>{escape(setup)}</code></pre></section>
<section class="two" id="team"><div class="owner"><small>{t[19]}</small>{profile(0, roles)}<hr style="border:0;border-top:1px solid #30423a"><small>{t[20]}</small>
{profile(1, roles)}{profile(2, roles)}</div>
<div><h2>{t[4]}</h2><p>{t[23]}</p><div class="actions"><a class="main" href="{issues}">{t[4]} ↗</a><a href="{repo}/blob/main/CONTRIBUTORS.md">{u[9]}</a></div></div></section>
</main><footer><bdi>© 2026 Sohel Yousef · ZIMAM</bdi><a href="{release}">{u[10]}</a><a href="{repo}">GitHub ↗</a></footer>
</body></html>"""
    put(site/path(key)/'index.html',page)
    for topic in ('fire', 'water'):
        write_topic(key, topic, t, u, roles)
    lng=' · '.join(f'[{val.splitlines()[0]}]({k}.md)' for k,val in locales.items())
    md=[lng,'# ZIMAM v2 · '+t[1],t[2],f'[{t[3]}]({release}) · [{t[4]}]({issues}) · [ZIMAM ↗]({canonical})',
        f"[{choices['fire']['link']}]({url(key, 'fire')}) · [{choices['water']['link']}]({url(key, 'water')})",
        '## Sadeem S13 · '+t[5],t[6],f'![{t[5]}](../docs/images/sadeem-{key}.png)',
        '## Yamm Y11 · '+t[7],t[8],'[Yamm V1 → Y11 · CSV](../docs/results/yamm-y11.csv)',f'![{t[7]}](../docs/images/yamm-{key}.png)',
        '## Athar A02 · '+land[0],land[1],land[2],f'![{land[4]}](../docs/images/athar-{key}.png)',
        f'[{land[6]} · CSV](../docs/results/athar-a02.csv)',land[3],f'[{land[5]}](../SECURITY.md)',
        '## '+t[9],t[10],t[11],u[2]+'　'+' · '.join(f'[{n}%](../docs/audio/alert-{n}.wav)' for n in (25,55,78,95)),
        '## '+t[12],t[13],t[14],'> '+t[15],
        '|'+t[16]+'|\n|---|---:|---:|---:|---:|\n'+'\n'.join('|'+'|'.join(row)+'|' for row in data),
        f'[{u[1]}](../docs/results/all-versions.csv)','## '+u[10],'\n'.join(f'- **{a}** · {b}' for a,b in steps),
        '## '+t[17],f'[{download} · EXE]({installer})',desktop_info,'### '+developer_setup,t[18],'~~~powershell\n'+setup+'\n~~~','## '+t[19],profile(0, roles, markdown=True),
        '## '+t[20],profile(1, roles, markdown=True),profile(2, roles, markdown=True),
        f'## [{t[4]}]({issues})',t[23]]
    put(root/'guides'/f'{key}.md','\n\n'.join(md))
urls = [url(code, topic) for topic in (None, 'fire', 'water') for code in locales]
put(site / 'sitemap.xml', '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    + ''.join(f'<url><loc>{escape(url)}</loc></url>\n' for url in urls) + '</urlset>')
put(site / 'sitemap.txt', '\n'.join(urls))
put(site/'.nojekyll','')
