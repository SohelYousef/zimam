from playwright.sync_api import sync_playwright
from pathlib import Path
p=Path(__file__).resolve().parent
with sync_playwright() as play:
 b=play.chromium.launch(channel="msedge",headless=True)
 page=b.new_page(viewport={"width":1320,"height":1060})
 page.set_default_timeout(5500)
 errors=[]
 page.on("pageerror",lambda e:errors.append(str(e)))
 page.goto((p/'S08.html').as_uri())
 def loaded():
  page.wait_for_function("Array.from(document.images).length===3 && Array.from(document.images).every(x=>x.naturalWidth>0)")
 print('rows',page.locator('#scores tr').count(),'errors',errors)
 assert page.locator('#scores tr').count()==8
 assert page.locator('#clip option').count()==22
 assert page.locator('#views i').count()==1
 loaded()
 page.screenshot(path=str(p/'desktop.png'))
 page.locator('#compare').screenshot(path=str(p/'inspect.png'))
 for n in page.locator('#clip option').evaluate_all("xs=>xs.map(x=>x.value)"):
  page.select_option('#clip',n);loaded()
 for n in ['v1','S02','S03','S04','S05','S06','S07','S08','spatial']:
  page.select_option('#left',n);loaded()
 for n in ['test05','test03','G03','WA8']:
  page.select_option('#series',n);loaded()
  page.locator('#next').click();loaded()
  page.locator('#prev').click();loaded()
 page.locator('#inspect').screenshot(path=str(p/'regions.png'))
 page.set_viewport_size({"width":390,"height":844})
 page.evaluate("window.scrollTo(0,0)")
 print('mobile',page.evaluate("document.documentElement.scrollWidth"),errors)
 assert page.evaluate("document.documentElement.scrollWidth")<=390 and not errors
 b.close()
