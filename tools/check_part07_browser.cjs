const fs=require('node:fs');
const path=require('node:path');
const {chromium}=require(process.env.TUTORIAL_PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(__dirname,'..');
const out=path.join(root,'outputs/review/part07-site');fs.mkdirSync(out,{recursive:true});
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.TUTORIAL_BROWSER_PATH});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000}});
    const errors=[];page.on('pageerror',e=>errors.push(String(e)));
    const base=process.env.TUTORIAL_SITE_URL||'http://127.0.0.1:18507';
    await page.goto(base+'/');
    if(await page.locator('.card-chapters a').count()!==36)throw Error('Expected 36 home chapter links');
    await page.goto(base+'/chapter/36/');
    await page.evaluate(async()=>{await document.fonts.ready;for(const img of document.querySelectorAll('article img'))img.loading='eager';});
    await page.locator('article img').first().waitFor();
    const checks=[];
    for(const width of [1440,390,320]){
      await page.setViewportSize({width,height:1000});
      await page.waitForTimeout(300);
      const result=await page.evaluate(()=>({width:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth+2,
        brokenImages:[...document.querySelectorAll('article img')].filter(i=>i.complete&&!i.naturalWidth).map(i=>i.src),
        formulas:document.querySelectorAll('article .katex').length,
        hiddenMarkersVisible:document.querySelector('article').textContent.includes('MEASURED_SERVICES'),
        appendixVIII:document.body.textContent.includes('第八部分 · 附录与练习')}));
      if(result.overflow||result.brokenImages.length||result.formulas<2||result.hiddenMarkersVisible||!result.appendixVIII)throw Error(JSON.stringify(result));
      checks.push(result);await page.screenshot({path:path.join(out,`chapter36-${width}.png`)});
    }
    await page.setViewportSize({width:1440,height:1000});
    await page.getByRole('heading',{name:'实际服务、精度与性能',exact:true}).scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(out,'chapter36-measurements.png')});
    await page.getByRole('button',{name:'搜索教程'}).click();
    await page.locator('#search input').fill('服务化部署');
    await page.locator('.pagefind-ui__result-link[href*="/chapter/36/"]').first().waitFor({timeout:15000});
    if(errors.length)throw Error(errors.join('\n'));
    fs.writeFileSync(path.join(root,'outputs/part07/browser-validation.json'),JSON.stringify({checks,searchChapter36:true,pageErrors:errors},null,2));
    console.log('Chapter36 browser checks passed: 1440/390/320px, formula/image/nav and search.');
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});

