from playwright.sync_api import sync_playwright
from pathlib import Path
p=Path(__file__).resolve().parent
with sync_playwright() as play:
 b=play.chromium.launch(channel="msedge",headless=True)
 page=b.new_page(viewport={"width":1280,"height":1040})
 page.set_default_timeout(5500)
 errors=[]
 page.on("pageerror",lambda e:errors.append(str(e)))
 page.goto((p/'S09.html').as_uri())
 def check():page.wait_for_function('document.images.length===4 && [...document.images].every(x=>x.naturalWidth>0)')
 print('rows',page.locator('#score tr').count(),'errors',errors)
 assert page.locator('#score tr').count()==9
 assert page.locator('#clip option').count()==27
 assert page.locator('#views i').count()==1
 check()
 page.screenshot(path=str(p/'desktop.png'))
 page.locator('#compare').screenshot(path=str(p/'comparison.png'))
 for n in page.locator('#clip option').evaluate_all("xs=>xs.map(x=>x.value)"):
  page.select_option('#clip',n);check()
 for n in ['v1','S02','S03','S04','S05','S06','S07','S08','S09']:
  page.select_option('#left',n);check()
 for n in ['W12','H01','IG4','AZ1','AZ2','AZ3','IG1','G03','S7','WA8']:
  page.select_option('#sampleClip',n);check()
  page.locator('#next').click();check()
  page.locator('#prev').click();check()
 page.locator('#conflict').check();page.locator('#extra').uncheck();page.locator('#extra').check()
 page.locator('#scene').screenshot(path=str(p/'scene.png'))
 for i in range(18):
  page.select_option('#examples',str(i));check()
 page.set_viewport_size({"width":390,"height":844})
 page.evaluate("window.scrollTo(0,0)")
 print('mobile',page.evaluate("document.documentElement.scrollWidth"),errors)
 assert page.evaluate("document.documentElement.scrollWidth")<=390 and not errors
 b.close()
