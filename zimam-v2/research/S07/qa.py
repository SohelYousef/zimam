from playwright.sync_api import sync_playwright
from pathlib import Path
p=Path(__file__).resolve().parent
with sync_playwright() as play:
 browser=play.chromium.launch(channel="msedge",headless=True)
 page=browser.new_page(viewport={"width":1350,"height":1030})
 page.set_default_timeout(5000)
 errors=[]
 page.on("pageerror",lambda e:errors.append(str(e)))
 page.goto((p/'S07.html').as_uri())
 print('errors',errors,'versions',page.locator('#versions tbody tr').count())
 assert page.locator('#versions tbody tr').count()==7
 assert page.locator('#bounds tbody tr').count()==6
 assert page.locator('#photo .aux').count()>=1
 assert page.locator('#photo .primary').count()>=1
 page.screenshot(path=str(p/'desktop.png'))
 page.locator('#inspect').scroll_into_view_if_needed()
 page.screenshot(path=str(p/'detail.png'))
 for key,num in [('cloud',16),('familiar',10),('flame',5),('light',12),('steam',6),('fog',16),('dust',8),('previous',62),('new',10),('late',36),('legacy',114),('training',10)]:
  page.select_option('#kind',key)
  assert page.locator('#testList option').count()==num,key
  page.locator('#next').click()
  page.locator('#prev').click()
  page.wait_for_function("document.querySelector('#photo img').naturalWidth>0")
 page.select_option('#kind','cloud')
 for key in ['v1','S02','S03','S04','S05','S06','S07']:page.select_option('#who',key)
 for layer in ['S07-extra','off','dense','sky']:page.select_option('#layer',layer)
 page.locator('#switch').click()
 assert page.locator('#who').input_value()=='S06'
 page.locator('#ref').click()
 assert not page.locator('#photo .ref').count()
 page.locator('#photo').click()
 page.locator('#close').click()
 page.locator('summary').first.click()
 for metric in ['count','offset','time']:page.select_option('#metric',metric)
 assert page.locator('#clips tbody tr').count()==18
 for width in [390,768,1350]:
  page.set_viewport_size({'width':width,'height':920})
  assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),width
 assert not errors,errors
 browser.close()
 print('OK')
