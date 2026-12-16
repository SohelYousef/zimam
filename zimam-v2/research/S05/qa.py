from pathlib import Path
from playwright.sync_api import sync_playwright
p=Path(__file__).resolve().parent
with sync_playwright() as play:
 browser=play.chromium.launch(channel="msedge",headless=True)
 page=browser.new_page(viewport={"width":1330,"height":955})
 page.set_default_timeout(5000)
 errors=[]
 page.on("pageerror",lambda ex:errors.append(str(ex)))
 page.goto((p/'S05.html').as_uri())
 print(errors,page.locator('#compare').inner_text())
 page.screenshot(path=str(p/'desktop.png'))
 assert page.locator('#sample option').count()==79
 assert page.locator('#focus option').count()==114
 for group in ['fresh','prior','all']:page.select_option('#clipset',group)
 for kind in ['smoke','fog','steam','dust','clear','mixed','errors','all']:page.select_option('#filter',kind)
 page.locator('#forward').click()
 page.locator('#photo').click()
 page.locator('#close').click()
 page.select_option('#metric','count')
 page.locator('[data-pic=G03]').click()
 page.select_option('#metric','time')
 for key in ['prior','web','new','all']:page.select_option('#subset',key)
 page.locator('#gallery button').last.click()
 page.locator('#close').click()
 page.locator('#boxes').click()
 page.locator('#next').click()
 page.locator('summary').last.click()
 assert page.locator('#credits tbody tr').count()==15
 assert page.locator('#times tbody tr').count()==18
 page.evaluate("""async()=>{for(let src of [...D.scenes.map(r=>r.src),...D.gallery.map(r=>r.src),...Object.values(D.proof)]){let im=new Image();im.src=src;await im.decode()}}""")
 page.set_viewport_size({"width":390,"height":820})
 print(page.evaluate('[innerWidth,document.body.scrollWidth]'),errors)
 assert page.evaluate('innerWidth>=document.body.scrollWidth') and not errors
 browser.close()
