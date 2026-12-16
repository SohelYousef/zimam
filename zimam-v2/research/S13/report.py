"""Generate a local Arabic comparison viewer. Only aggregate values and clip IDs are embedded."""
from pathlib import Path
import json,csv,html
p=Path('.local/sadeem/S13')
r=json.loads((p/'comparison.json').read_bytes())
d=list(csv.DictReader((p/'all-versions.csv').open(encoding="utf-8-sig")))
def cells(values):
 return '<tr>'+''.join(f'<td>{x}</td>' for x in values)+'</tr>'
summary=''.join(cells([s['version'],s['old_positive'],s['negative_alerts'],s['edmonton'],s['heinola'],s['any_clip'],s['alerts']]) for s in r['metrics'])
records={k:[[a["version"],int(a["requests"]),a["first_request_video_s"]]for a in d if a['key']==k]for k in r['clips']}
assert all(len(data)==13 for data in records.values())
template="""<!doctype html><html dir="rtl" lang="ar"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>سديم S13 | مقارنة النسخ</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 22px 65px;background:#0b100e;color:#edf5eb;font:16px/1.75 "Segoe UI",Tahoma,sans-serif;max-width:1160px}
header,nav,.t,.choices{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px}
h1{font-size:clamp(26px,4.4vw,47px);margin:14px 0 0}h2{font-size:22px;margin:0 0 12px}
strong,a,b{color:#c1ee79}p{color:#bdcbbf;margin:6px 0 14px}a{text-decoration:none;border-bottom:1px solid #67904b}header{border-bottom:1px solid #4d6345;padding-bottom:14px}header b{letter-spacing:4px;font:700 19px Consolas}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:22px 0}
.grid div,section{border:1px solid #304032;border-radius:12px;background:#111b15;padding:20px}
.grid strong{display:block;font:700 33px/1.45 Consolas;direction:ltr;text-align:right}.grid small{color:#a7bbab}
section{margin-top:16px;overflow:auto}table{width:100%;border-collapse:collapse;min-width:540px}
th,td{text-align:center;padding:6px;border-bottom:1px solid #27382c;font-variant-numeric:tabular-nums}th{color:#afc298;font-size:14px}
tbody tr:last-child,.hot{color:#c1ee79;background:#1f321d;font-weight:700}tbody tr:hover{background:#233625}img{border-radius:8px;width:100%;display:block}
select,button{padding:9px 14px;background:#22341d;border:1px solid #69834c;color:#e2f5c2;cursor:pointer;border-radius:7px;font:inherit}
button:hover,select:hover{background:#334831}.bar{height:8px;border-radius:4px;background:#a6d568;display:inline-block}
#bars div{display:grid;grid-template-columns:56px 1fr 50px 110px;align-items:center;gap:10px;padding:4px;border-bottom:1px solid #253328;font:15px/1.5 Consolas}
#bars{margin-top:14px;min-width:285px}.note{color:#ffcb86}footer{margin-top:18px;color:#99aa9e}
</style>
<header><b dir="ltr">ZIMAM   /   SADEEM   S13</b><nav><a href="all-versions.csv">الجدول الكامل</a><a href="summary.csv">الملخص</a><a href="user-flame.csv">مربعات اللهب</a></nav></header>
<h1>رصد اللهب وتجميع التنبيهات</h1>
<p>مقارنة محلية بين 13 إصدارًا على 50 مقطعًا و4,689 عينة. الأرشيف يشمل بيانات تدريب وتطوير واختبار.</p>
<div class="grid"><div>طلبات الأرشيف<strong>73 → 42</strong><small>بقي 35 مقطعًا فيه طلب واحد على الأقل</small></div>
<div>طلبات فيديو التجربة<strong>8 → 1</strong><small>أول طلب عند 20.35 ثانية في النسختين</small></div>
<div>تطابق اللهب في الفيديو<strong>11 / 15</strong><small>في لقطات مراجعة مختارة من المقطع نفسه</small></div>
<div>تنبيهات خاطئة قديمة<strong>1 → 1</strong><small>على ثمانية مقاطع سلبية</small></div></div>
<section><h2>من شاشة البرنامج</h2><p>المربعات الحمراء للهَب، والخضراء والصفراء لتتبّع الدخان. الدرجة تخص النموذج ولا تساوي احتمال الحريق.</p><img src="independent.png" alt="رصد اللهب والدخان بواجهة زمام">
<div class="t"><h2>تجربة النغمة</h2><div class="choices" dir="ltr" id="sounds"></div></div><p>اضغط على درجة لسماع النغمة. يعلو مستوى الإشارة وتتقارب النبضات مع ارتفاع الدرجة. لا يُعدّل البرنامج صوت النظام.</p></section>
<section><h2>مقارنة الإصدارات</h2><p>أعداد المقاطع هنا تعني ورود طلب واحد على الأقل. يبيّن عمود الطلبات الخاطئة عدد الطلبات في المجموعة السلبية التاريخية فقط.</p>
<table><thead><tr><th>الإصدار</th><th>إيجابي قديم / 10</th><th>طلبات خاطئة</th><th>إدمونتون / 4</th><th>هاينولا / 2</th><th>مقاطع / 50</th><th>كل الطلبات</th></tr></thead><tbody>{{SUMMARY}}</tbody></table>
<p class="note">نقص عدد الطلبات وحده لا يثبت أن كل طلب مدمج يخص الحريق نفسه. قد يدمج الترابط المكاني حالتين متقاربتين.</p></section>
<section><div class="t"><h2>نتيجة كل مقطع</h2><label>المقطع <select dir="ltr" id="clip"></select></label></div><p>من اليسار إلى اليمين يظهر الإصدار ثم عدد الطلبات وتوقيت أول طلب بالثواني. التوقيت اسمي في المقتطفات المعاد تركيبها.</p><div dir="ltr" id="bars"></div></section>
<footer>تستند المقارنة إلى السجلات السابقة ونتائج S13 على الإطارات المقابلة. راجع دليل S13 لحدود القياس. بيانات التدريب الجديدة من <a href="https://huggingface.co/datasets/Kyoma001/IGNITE-fire-dataset">IGNITE</a>، من إعداد Wang وزملائه، وفق <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. جرى قص المقتطفات وتصغيرها ووسم مناطق منها.</footer>
<script>
const data={{DATA}},sel=document.getElementById('clip'),bars=document.getElementById('bars')
function show(){
  bars.replaceChildren()
  const rows=data[sel.value],max=Math.max(1,...rows.map(v=>v[1]))
  for(const [name,n,sec] of rows){
    const row=document.createElement('div')
    if(name==='S13')row.className='hot'
    for(const text of [name,'',String(n),sec===''?'—':Number(sec).toFixed(2)+' s']){
      const span=document.createElement('span')
      if(text===''){span.className='bar';span.style.width=(n/max*100)+'%'}
      span.textContent=text
      row.append(span)
    }
    bars.append(row)
  }
}
for(const key of Object.keys(data))sel.add(new Option(key,key))
sel.value='F2';sel.onchange=show;show()
let audio
for(const n of [25,55,78,95]){
  const btn=document.createElement('button')
  btn.textContent=n+'%'
  btn.onclick=()=>{if(audio)audio.pause();audio=new Audio('alert-'+n+'.wav');audio.play()}
  document.getElementById('sounds').append(btn)
}
</script></html>"""
(p/'S13.html').write_text(template.replace('{{SUMMARY}}',summary).replace('{{DATA}}',json.dumps(records)),'utf8')
