from playwright.sync_api import sync_playwright
from pathlib import Path
p=Path(__file__).resolve().parent
with sync_playwright() as play:
 b=play.chromium.launch(channel="msedge",headless=True)
 page=b.new_page(viewport={"width":1280,"height":1040})
 page.set_default_timeout(11000)
 errors=[]
 page.on("pageerror",lambda e:errors.append(str(e)))
 page.goto((p/'S12.html').as_uri())
 def check():page.wait_for_function('document.images.length===2 && [...document.images].every(x=>x.naturalWidth>0)')
 check()
 assert page.locator('#score tr').count()==12
 assert page.locator('#clip option').count()==50
 assert page.locator('#sampleClip option').count()==20
 page.screenshot(path=str(p/'desktop.png'))
 page.locator('#scene').screenshot(path=str(p/'scene.png'))
 for k in page.locator('#clip option').evaluate_all('nodes=>nodes.map(n=>n.value)'):
  page.select_option('#clip',k)
  assert page.locator('#detail tr').count()==12
 for k in page.locator('#sampleClip option').evaluate_all('nodes=>nodes.map(n=>n.value)'):
  page.select_option('#sampleClip',k);check()
  if page.locator('#next').is_enabled():page.locator('#next').click();check()
  if page.locator('#prev').is_enabled():page.locator('#prev').click();check()
 page.select_option('#sampleClip','RAW2')
 page.locator('#showref').uncheck();page.locator('#showref').check()
 page.locator('#seek').fill('0');page.locator('#play').click()
 page.wait_for_function("document.querySelector('#seek').value>9")
 page.locator('#play').click();check()
 page.set_viewport_size({"width":390,"height":844})
 page.evaluate("window.scrollTo(0,0)")
 print('mobile',page.evaluate("document.documentElement.scrollWidth"),errors)
 assert page.evaluate("document.documentElement.scrollWidth")<=390 and not errors
 b.close()
