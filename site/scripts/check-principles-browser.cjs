const fs=require('node:fs');
const {chromium}=require(process.env.TUTORIAL_PLAYWRIGHT_MODULE||'playwright');
const demos=[['broadcast',3],['matrix',5],['probability',6],['gradient',9],['pool',11],['attention',13],['cache',16],['agent',26],['gpu',30]];
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.TUTORIAL_BROWSER_PATH});
 const page=await browser.newPage({viewport:{width:1440,height:1100}});const errors=[];page.on('pageerror',e=>errors.push(String(e)));
 const base=process.env.TUTORIAL_SITE_URL||'http://127.0.0.1:4321';const reports=[];
 const assert=(yes,name)=>{if(!yes)throw Error(name);};
 for(const [kind,chapter] of demos){
  await page.goto(base+'/chapter/'+String(chapter).padStart(2,'0')+'/');
  const root=page.locator(`principle-demo[data-kind="${kind}"]`);await root.waitFor();await page.waitForFunction(k=>document.querySelector(`principle-demo[data-kind="${k}"]`)?.dataset.ready==='true',kind);
  const field=k=>root.locator(`[data-field="${k}"]`),action=k=>root.locator(`[data-action="${k}"]`),text=()=>root.locator('[data-stage]').textContent();
  if(kind==='broadcast'){
   assert((await text()).includes('11'),'initial mapping');await field('preset').selectOption('invalid');assert((await text()).includes('不能广播'),'incompatible shapes');assert(await action('step').isDisabled(),'invalid broadcast disabled');await field('preset').selectOption('column');for(let i=0;i<5;i++)await action('step').click();assert(await action('step').isDisabled(),'all broadcast cells complete');assert((await text()).includes('32'),'column broadcasting');await field('preset').selectOption('row');
  }else if(kind==='matrix'){
   await field('preset').selectOption('rotate');await field('v0').fill('2');await field('v0').press('Tab');assert((await text()).includes('[-1,2]'),'rotation result');await field('preset').selectOption('singular');assert((await text()).includes('det=0'),'singular transform');await action('reset').click();assert((await root.locator('[data-status]').textContent()).includes('t=0'),'matrix reset');await action('step').click();assert((await root.locator('[data-status]').textContent()).includes('t=0.1'),'interpolation step');
  }else if(kind==='probability'){
   await field('p').fill('1');await field('p').press('Tab');await action('batch').click();assert((await text()).includes('成功 100 次 / 共 100 次'),'probability endpoint 1');await field('p').fill('0');await field('p').press('Tab');await action('step').click();assert((await text()).includes('成功 0 次 / 共 1 次'),'probability endpoint 0');await field('p').fill('0.3');await field('p').press('Tab');await action('batch').click();const first=await text();await action('reset').click();await action('batch').click();assert(await text()===first,'seed reproducibility');
  }else if(kind==='gradient'){
   await action('step').click();assert((await text()).includes('w=-1.8'),'gradient update');await field('rate').fill('1.2');await field('rate').press('Tab');await action('step').click();assert((await text()).includes('6.6'),'divergent update');assert(await action('step').isDisabled(),'outside graph stops');await field('rate').fill('0.15');await field('rate').press('Tab');
  }else if(kind==='pool'){
   await action('step').click();assert((await text()).includes('最大值 3'),'pool winner');await field('mode').selectOption('backward');await field('upstream').fill('2');await field('upstream').press('Tab');await action('step').click();assert((await text()).includes('上游梯度均设为 2'),'pool backward');const pixel=root.locator('[data-pool="0"]');await pixel.fill('9');await pixel.press('Tab');assert((await text()).includes('最大值 9'),'editable max');await action('reset').click();
  }else if(kind==='attention'){
   await field('causal').selectOption('yes');for(let i=0;i<3;i++)await action('step').click();assert((await text()).includes('[2,0]'),'masked attention output');assert((await text()).includes('−∞'),'masked scores');await field('query').selectOption('2');await field('causal').selectOption('no');const q=root.locator('[data-attention="q:4"]');await q.fill('0');await q.press('Tab');const q2=root.locator('[data-attention="q:5"]');await q2.fill('0');await q2.press('Tab');for(let i=0;i<3;i++)await action('step').click();assert((await text()).includes('[1,1]'),'uniform attention mean');await action('reset').click();
  }else if(kind==='cache'){
   for(let i=0;i<4;i++)await action('step').click();assert((await text()).includes('无缓存 25 个，有缓存 7 个'),'cache cumulative count');assert((await text()).includes('历史全部 7 个 Key'),'cache still reads history');await field('prompt').fill('1');await field('prompt').press('Tab');assert((await text()).includes('无缓存 1 个，有缓存 1 个'),'prefill reset');
  }else if(kind==='agent'){
   await field('route').selectOption('blocked');await action('step').click();await action('step').click();assert((await text()).includes('工具调用数：0'),'blocked route');assert(await action('step').isDisabled(),'blocked stops');await field('route').selectOption('course');for(let i=0;i<6;i++)await action('step').click();assert((await text()).includes('检查与保存状态'),'full course route');await action('reset').click();
  }else if(kind==='gpu'){
   for(let i=0;i<3;i++)await action('step').click();assert((await text()).includes('本块和=36'),'block zero sum');await field('block').selectOption('1');for(let i=0;i<3;i++)await action('step').click();assert((await text()).includes('本块和=100'),'block one sum');await action('reset').click();
  }
  await action('play').click();await page.waitForTimeout(100);assert(await action('play').textContent()==='暂停','play button '+kind);await action('play').click();const paused=await root.locator('[data-status]').textContent();await page.waitForTimeout(750);assert(await root.locator('[data-status]').textContent()===paused,'pause stops timer '+kind);
  for(const width of [1440,390,320]){await page.setViewportSize({width,height:1100});await page.waitForTimeout(200);await root.scrollIntoViewIfNeeded();assert(!await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2),'page overflow '+kind+' '+width);const overflow=await root.evaluate(el=>el.scrollWidth>el.clientWidth+2);assert(!overflow,'demo overflow '+kind+' '+width);await root.screenshot({path:`qa/${kind}-${width}.png`});}
  reports.push({kind,chapter,viewports:[1440,390,320],passed:true});console.log(kind+' passed');await page.setViewportSize({width:1440,height:1100});
 }
 assert(errors.length===0,'no JavaScript errors');fs.writeFileSync('qa/principles-browser.json',JSON.stringify({base,reports,errors},null,2));await browser.close();
})().catch(e=>{console.error(e);process.exit(1);});
