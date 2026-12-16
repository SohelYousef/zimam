from playwright.sync_api import sync_playwright
from pathlib import Path
root=Path(__file__).resolve().parent
with sync_playwright() as play:
 browser=play.chromium.launch(channel='msedge',headless=True)
 page=browser.new_page(viewport={"width":1320,"height":930})
 errors=[]
 page.on('pageerror',lambda ex:errors.append(str(ex)))
 page.goto((root/'S03.html').as_uri())
 page.set_default_timeout(4000)
 print('initial',page.locator('#cards').inner_text(),errors)
 page.screenshot(path=str(root/'screen.png'))
 page.locator('[data-set="prior"]').click()
 page.locator('[data-set="retention"]').click()
 assert page.locator('#focus option').count()==69
 page.evaluate("""async()=>{let f=document.querySelector('#focus');for(let i=0;i<f.options.length;i++){f.selectedIndex=i;f.dispatchEvent(new Event('change'));let a=[...document.querySelectorAll('#gallery img')];if(a.length!=3)throw Error('missing image');await Promise.all(a.map(im=>im.decode()))}}""")
 page.select_option('#subset','web')
 page.locator('#next').click()
 page.locator('#gallery article').first.click()
 assert page.locator('dialog').is_visible()
 page.locator('#close').click()
 page.locator('#boxes').click()
 page.locator('#boxes').click()
 page.evaluate("document.getElementById('frames').scrollIntoView()")
 page.screenshot(path=str(root/'gallery.png'))
 page.locator('summary').last.click()
 assert page.locator('#materials tbody tr').count()==28
 page.set_viewport_size({'width':390,'height':820})
 print('mobile',page.evaluate('[document.body.scrollWidth,innerWidth]'),errors)
 assert page.evaluate("document.body.scrollWidth<=innerWidth") and not errors
 browser.close()
