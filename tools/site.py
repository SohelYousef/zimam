"""Build the static multilingual site and matching repository guides with Python 3."""
import csv
import json
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parents[1]
site = root / 'docs'
web = 'https://sohelyousef.github.io/zimam/'
repo = 'https://github.com/SohelYousef/zimam'
release = repo + '/releases/tag/v2.1.0'
issues = repo + '/issues/new?title=ZIMAM%20v2%20%7C%20'
locales = json.loads((root / 'tools/locales.json').read_text('utf-8'))
rows = list(csv.DictReader((site / 'results/summary.csv').open(encoding='utf-8-sig')))
assert len(rows) == 13
setup = r"""git clone --branch v2.1.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision
.\.venv\Scripts\python.exe -m pip install -r zimam-v2/requirements-display.txt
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


def fig(model,caption):
    file = prefix + 'images/' + model + '-' + key + '.png'
    title = 'Sadeem S13' if model=='sadeem' else 'Yamm Y11'
    loading = 'fetchpriority="high"' if model=='sadeem' else 'loading="lazy"'
    return f'<figure><a href="{file}"><img width="{1360 if model == "yamm" else 1450}" height="{800 if model == "yamm" else 900}" {loading} src="{file}" alt="{title} · {caption}"></a><figcaption class="line"><bdi>{title} · {caption}</bdi><a href="{file}">{u[6]} ↗</a></figcaption></figure>'
alternates='\n'.join(f'<link rel="alternate" hreflang="{lang(k)}" href="{web}{path(k)}">' for k in locales)
for key,source in locales.items():
    raw=source.splitlines()
    t=[escape(line) for line in raw]
    assert len(t)==29
    u=t[24].split('|')
    names=t[16].split('|')
    prefix='../' if key!='en' else './'
    canonical=web+path(key)
    direction='rtl' if key=='ar' else 'ltr'
    nav=''.join(f'<a lang="{lang(k)}" hreflang="{lang(k)}" href="{prefix}{path(k)}"'+(' aria-current="page"' if k==key else '')+'>'+val.splitlines()[0]+'</a>' for k,val in locales.items())
    steps=list(zip(milestones,t[25].split('|'),strict=True))
    data=[[r[x] for x in ('version','old_positive','negative_alerts','any_clip','alerts')] for r in rows]
    table=''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in data)
    story=''.join(f'<li><bdi><strong>{a}</strong></bdi> · {b}</li>' for a,b in steps)
    headers=''.join(f'<th scope="col">{h}</th>' for h in names)
    sounds=''.join(f'<a dir="ltr" href="{prefix}audio/alert-{n}.wav">▷ {n}%</a>' for n in (25,55,78,95))
    photo=web+'images/sadeem-'+key+'.png'
    roles = profiles(raw)
    schema={'@context':'https://schema.org','@type':'SoftwareSourceCode','name':'ZIMAM','version':'2.1.0','url':canonical,'codeRepository':repo,'description':raw[2],'image':photo,'inLanguage':lang(key),'programmingLanguage':'Python','author':person(0, roles),'contributor':[person(i, roles) for i in (1, 2)]}
    page=f"""<!doctype html>
<html lang="{lang(key)}" dir="{direction}">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ZIMAM v2 · {t[1]}</title>
<meta name="description" content="{t[2]}">
<meta name="author" content="Sohel Yousef">
<meta name="theme-color" content="#0a100f">
<link rel="canonical" href="{canonical}">
{alternates}
<link rel="alternate" hreflang="x-default" href="{web}">
<link rel="icon" href="{prefix}mark.svg" type="image/svg+xml">
<link rel="stylesheet" href="{prefix}site.css">
<meta property="og:type" content="website"><meta property="og:site_name" content="ZIMAM">
<meta property="og:title" content="ZIMAM v2 · {t[1]}">
<meta property="og:description" content="{t[2]}">
<meta property="og:image" content="{photo}"><meta property="og:image:alt" content="Sadeem S13 · {t[5]}">
<meta property="og:url" content="{canonical}">
<meta name="twitter:card" content="summary_large_image">
<script type="application/ld+json">{json.dumps(schema,ensure_ascii=False)}</script>
</head>
<body>
<header><div class="logo" dir="ltr"><img width="39" height="36" src="{prefix}mark.svg" alt=""> ZIMAM</div>
<nav dir="ltr">{nav}</nav></header>
<main>
<div class="hero"><div><span class="tag"><bdi>V2.1.0</bdi>　/　{u[4]}</span>
<h1>{t[1]}</h1><p>{t[2]}</p>
<div class="actions"><a class="main" href="{release}">{t[3]} ↗</a><a href="{issues}">{t[4]}</a></div>
<nav><a href="#install">{u[7]}</a><a href="#results">{u[8]}</a><a href="#team">{u[9]}</a></nav>
</div>{fig('sadeem',t[5])}</div>
<section class="two"><div><span class="tag" dir="ltr">01　/　SADEEM S13</span><h2>{t[5]}</h2><p>{t[6]}</p></div>
<div><h3>{t[9]}</h3><p>{t[10]}</p><p>{t[11]}</p><div class="audio"><strong>{u[2]}</strong>{sounds}</div></div></section>
<section class="unit">{fig('yamm',t[7])}<div><span class="tag water" dir="ltr">02　/　YAMM Y11</span><h2>{t[7]}</h2><p>{t[8]}</p><a dir="ltr" href="{prefix}results/yamm-y11.csv" download>Yamm V1 → Y11 · CSV</a></div></section>
<section id="results"><span class="tag" dir="ltr">03　/　V1 → S13</span>
<div class="two"><div><h2>{t[12]}</h2><p>{t[13]}</p><p>{t[14]}</p></div>
<div class="chart"><p>{u[5]} · 50</p><div dir="ltr" class="bar">S12<i style="width:100%"></i>73</div><div dir="ltr" class="bar">S13<i style="width:57.53%"></i>42</div>
<b dir="ltr">−42.5%</b><br><a href="{prefix}results/all-versions.csv" download>{u[1]} · CSV</a></div></div>
<aside>{t[15]}</aside>
<div class="table"><table><thead><tr>{headers}</tr></thead><tbody>{table}</tbody></table></div>
<details open><summary>{u[10]}</summary><ul>{story}</ul></details></section>
<section class="two" id="install"><div><h2>{t[17]}</h2><p>{t[18]}</p><a href="{repo}">{u[3]} · GitHub ↗</a></div>
<pre dir="ltr"><code>{escape(setup)}</code></pre></section>
<section class="two" id="team"><div class="owner"><small>{t[19]}</small>{profile(0, roles)}<hr style="border:0;border-top:1px solid #30423a"><small>{t[20]}</small>
{profile(1, roles)}{profile(2, roles)}</div>
<div><h2>{t[4]}</h2><p>{t[23]}</p><div class="actions"><a class="main" href="{issues}">{t[4]} ↗</a><a href="{repo}/blob/main/CONTRIBUTORS.md">{u[9]}</a></div></div></section>
</main><footer><bdi>© 2026 Sohel Yousef · ZIMAM</bdi><a href="{release}">{u[10]}</a><a href="{repo}">GitHub ↗</a></footer>
</body></html>"""
    put(site/path(key)/'index.html',page)
    lng=' · '.join(f'[{val.splitlines()[0]}]({k}.md)' for k,val in locales.items())
    md=[lng,'# ZIMAM v2 · '+t[1],t[2],f'[{t[3]}]({release}) · [{t[4]}]({issues}) · [ZIMAM ↗]({canonical})',
        '## Sadeem S13 · '+t[5],t[6],f'![{t[5]}](../docs/images/sadeem-{key}.png)',
        '## Yamm Y11 · '+t[7],t[8],'[Yamm V1 → Y11 · CSV](../docs/results/yamm-y11.csv)',f'![{t[7]}](../docs/images/yamm-{key}.png)',
        '## '+t[9],t[10],t[11],u[2]+'　'+' · '.join(f'[{n}%](../docs/audio/alert-{n}.wav)' for n in (25,55,78,95)),
        '## '+t[12],t[13],t[14],'> '+t[15],
        '|'+t[16]+'|\n|---|---:|---:|---:|---:|\n'+'\n'.join('|'+'|'.join(row)+'|' for row in data),
        f'[{u[1]}](../docs/results/all-versions.csv)','## '+u[10],'\n'.join(f'- **{a}** · {b}' for a,b in steps),
        '## '+t[17],t[18],'~~~powershell\n'+setup+'\n~~~','## '+t[19],profile(0, roles, markdown=True),
        '## '+t[20],profile(1, roles, markdown=True),profile(2, roles, markdown=True),
        f'## [{t[4]}]({issues})',t[23]]
    put(root/'guides'/f'{key}.md','\n\n'.join(md))
urls = [web + path(code) for code in locales]
put(site / 'sitemap.xml', '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    + ''.join(f'<url><loc>{escape(url)}</loc></url>\n' for url in urls) + '</urlset>')
put(site / 'sitemap.txt', '\n'.join(urls))
put(site/'.nojekyll','')
