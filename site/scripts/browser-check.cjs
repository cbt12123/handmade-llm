const fs=require('node:fs');
const path=require('node:path');
const { chromium }=require(process.env.TUTORIAL_PLAYWRIGHT_MODULE||'playwright');
const base=process.env.TUTORIAL_SITE_URL||'http://192.168.50.180:8080';
const out=path.resolve('qa');fs.mkdirSync(out,{recursive:true});
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.TUTORIAL_BROWSER_PATH});
  const context=await browser.newContext({viewport:{width:1440,height:1000}});
  const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(String(e)));
  const checks=[];
  function check(name,passed,detail){checks.push({name,passed,detail});if(!passed)throw Error(name+': '+JSON.stringify(detail));}
  await page.goto(base+'/');await page.screenshot({path:path.join(out,'home-desktop.png'),fullPage:true});
  check('36 chapter links on home',await page.locator('.card-chapters a').count()===36);
  await page.getByRole('button',{name:'搜索教程'}).click();await page.locator('#search input').fill('梯度');
  await page.waitForSelector('.pagefind-ui__result-link');
  check('Chinese full-text search',await page.locator('.pagefind-ui__result-link').count()>0);
  await page.screenshot({path:path.join(out,'search.png')});await page.locator('#search-close').click();
  const reports=[];
  for(let i=1;i<=36;i++){
    await page.goto(base+'/chapter/'+String(i).padStart(2,'0')+'/');
    await page.evaluate(async()=>{await document.fonts.ready;for(const img of document.querySelectorAll('article img'))img.loading='eager';await Promise.all([...document.querySelectorAll('article img')].map(img=>img.complete?Promise.resolve():new Promise(resolve=>{img.onload=resolve;img.onerror=resolve;})));});
    const desktop=await page.evaluate(()=>({title:document.querySelector('h1').textContent,math:document.querySelectorAll('.katex').length,brokenImages:[...document.querySelectorAll('article img')].filter(i=>!i.naturalWidth).map(i=>i.src),overflow:document.documentElement.scrollWidth>innerWidth+2,text:document.querySelector('article').textContent.length,copyButtons:document.querySelectorAll('.copy-code').length}));
    await page.setViewportSize({width:390,height:844});await page.waitForTimeout(250);
    const mobileOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2);
    check('Chapter '+i+' rendering',desktop.brokenImages.length===0&&!desktop.overflow&&!mobileOverflow&&desktop.text>1000,{...desktop,mobileOverflow});
    if([1,9,18,24,31,35,36].includes(i)){await page.screenshot({path:path.join(out,`chapter-${i}-mobile.png`)});await page.setViewportSize({width:1440,height:1000});await page.screenshot({path:path.join(out,`chapter-${i}-desktop.png`)});}else await page.setViewportSize({width:1440,height:1000});
    reports.push({chapter:i,...desktop,mobileOverflow});
  }
  await page.goto(base+'/chapter/09/');
  const img=page.locator('article img').first();await img.click();check('Image zoom',await page.locator('#image-dialog').evaluate(d=>d.open));await page.locator('#image-close').click();
  await page.locator('.copy-code').first().click();check('Code copy over LAN HTTP',await page.locator('.copy-code').first().textContent()==='已复制');
  await page.evaluate(()=>window.scrollTo(0,900));await page.waitForTimeout(350);await page.reload();await page.waitForTimeout(350);check('Reading position restored',await page.evaluate(()=>scrollY)>500);
  await page.goto(base+'/');check('Continue reading link',await page.locator('#resume').isVisible());
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(out,'home-mobile.png'),fullPage:true});
  await page.locator('#menu-toggle').click();check('Mobile chapter navigation',await page.locator('#menu-toggle').getAttribute('aria-expanded')==='true');await page.locator('#sidebar a[href="/chapter/11/"]').click();await page.waitForURL('**/chapter/11/');
  check('Mobile menu closes after navigation',!(await page.locator('body').evaluate(b=>b.classList.contains('menu-open'))));
  const manifest=await (await page.request.get(base+'/course-manifest.json')).json();
  const practice=manifest.documents.find(d=>d.source==='assets/practice/part03.md');await page.goto(base+practice.url);
  const answer=page.locator('details.answer').first();check('Reference answers initially folded',!(await answer.evaluate(d=>d.open)));
  await page.locator('article').getByRole('link',{name:'参考答案',exact:true}).first().click();check('Answer link reveals reference answer',await answer.evaluate(d=>d.open));
  await page.goto(base+'/resources/?folder=assets/part05/skills');check('Skills attachment directory filter',await page.locator('[data-source]:visible').count()>0);
  const raw=manifest.attachments.find(d=>d.source==='script/part05/26_learning_assistant.py')||manifest.attachments.find(d=>d.source.startsWith('script/part05/'));
  await page.goto(base+raw.url);check('Source attachment viewer',await page.locator('.prose pre code').count()===1);
  const pdf=await page.request.get(base+'/files/output/pdf/course-complete.pdf');check('Complete PDF download',pdf.status()===200&&(await pdf.body()).length>6000000);
  check('No browser JavaScript errors',errors.length===0,errors);
  fs.writeFileSync(path.join(out,'browser-report.json'),JSON.stringify({base,checks,reports,errors},null,2));
  console.log(JSON.stringify({checks:checks.length,chapters:reports.length,errors},null,2));await browser.close();
})().catch(e=>{console.error(e);process.exit(1);});
