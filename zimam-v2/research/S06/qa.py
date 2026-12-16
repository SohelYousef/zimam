from playwright.sync_api import sync_playwright
from pathlib import Path
p=Path(__file__).resolve().parent
with sync_playwright() as play:
 browser=play.chromium.launch(channel="msedge",headless=True)
 page=browser.new_page(viewport={"width":1320,"height":1030})
 page.set_default_timeout(5000)
 errors=[]
 page.on("pageerror",lambda ex:errors.append(str(ex)))
 page.goto((p/'S06.html').as_uri())
 print(errors,page.locator('#cards').inner_text())
 assert page.locator('#videos tbody tr').count()==6
 assert page.locator('#classes tbody tr').count()==5
 assert page.locator('#alt tbody tr').count()==5
 assert page.locator('#photo .suggestion').count()==1
 page.locator('#aux').click()
 assert page.locator('#photo .suggestion').count()==0
 page.locator('#aux').click()
 page.evaluate('window.scrollTo(0,0)')
 page.screenshot(path=str(p/'desktop.png'))
 for k,count in [('light',12),('fog',16),('steam',6),('dust',8),('all',62),('train',10),('legacy',114)]:
  page.select_option('#kind',k)
  assert page.locator('#list option').count()==count,k
  page.locator('#next').click()
  page.locator('#prev').click()
  assert page.locator('#photo img').evaluate('im=>im.complete && im.naturalWidth>0')
 page.select_option('#kind','all')
 for k in ['v1','S02','S03','S04','S05','S06']:page.select_option('#who',k)
 page.locator('#switch').click()
 assert page.locator('#who').input_value()=='S05'
 page.locator('#ref').click()
 assert not page.locator('#photo .ref').count()
 page.locator('#photo').click()
 page.locator('#close').click()
 page.locator('summary').first.click()
 for metric in ['count','offset','time']:page.select_option('#metric',metric)
 assert page.locator('#clips tbody tr').count()==18
 for width in [390,768,1320]:
  page.set_viewport_size({'width':width,'height':920})
  assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),width
 assert not errors,errors
 browser.close()
 print('OK')
