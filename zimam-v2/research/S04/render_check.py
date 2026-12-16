from playwright.sync_api import sync_playwright
from pathlib import Path
root=Path(__file__).resolve().parent
with sync_playwright() as play:
 browser=play.chromium.launch(channel='msedge',headless=True)
 page=browser.new_page(viewport={"width":1320,"height":930})
 errors=[]
 page.on("pageerror",lambda ex:errors.append(str(ex)))
 page.goto((root/'S04.html').as_uri())
 page.set_default_timeout(7000)
 print('initial',page.locator('#cards').inner_text(),errors)
 page.screenshot(path=str(root/'screen.png'))
 assert page.locator('#proof button').count()==2
 page.locator('#proof button').first.click()
 assert page.locator('dialog').is_visible()
 page.locator('#close').click()
 for key in ['W12','H10','H01','H03','W18']:page.select_option('#scene',key)
 page.locator('summary').first.click()
 for mode in ['detail','filtered','motion','S04','directional']:page.select_option('#variant',mode)
 page.select_option('#metric','count')
 page.select_option('#metric','time')
 assert page.locator('#cliptable tbody tr').count()==14
 page.locator('[data-proof]').first.click()
 page.locator('#close').click()
 page.evaluate("document.getElementById('video').scrollIntoView()")
 page.screenshot(path=str(root/'timings.png'))
 for sub in ['new','prior','web','all']:page.locator('[data-set='+sub+']').click()
 assert page.locator('#focus option').count()==114
 page.evaluate("""async()=>{let f=document.querySelector('#focus');for(let i=0;i<f.options.length;i++){f.selectedIndex=i;f.dispatchEvent(new Event('change'));let a=[...document.querySelectorAll('#gallery img')];if(a.length!=4)throw Error('missing image');await Promise.all(a.map(im=>im.decode()))}await Promise.all(Object.values(D.proofs).map(async s=>{let i=new Image;i.src=s;await i.decode()}))}""")
 page.select_option('#subset','negative')
 assert page.locator('#focus option').count()==55
 page.locator('#next').click()
 page.locator('#prev').click()
 page.locator('#gallery button').last.click()
 page.locator('#close').click()
 page.locator('#boxes').click()
 page.locator('#boxes').click()
 page.evaluate("document.getElementById('images').scrollIntoView()")
 page.screenshot(path=str(root/'gallery.png'))
 page.locator('summary').last.click()
 assert page.locator('#credits tbody tr').count()==24
 page.set_viewport_size({'width':390,'height':820})
 print('mobile',page.evaluate('[document.body.scrollWidth,innerWidth]'),errors)
 assert page.evaluate("document.body.scrollWidth<=innerWidth") and not errors
 browser.close()
