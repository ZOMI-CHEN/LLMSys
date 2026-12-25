// Optional offline exports. Run with Playwright and a local Chrome installation.
const {chromium} = require('playwright')
const {pathToFileURL} = require('node:url')
const path = require('node:path')
const assert = require('node:assert/strict')

async function exportLabs() {
  const browser = await chromium.launch({channel:'chrome'})
  try {
    const page = await browser.newPage({viewport:{width:840,height:960},deviceScaleFactor:2})
    const errors = []
    page.on('pageerror', e => errors.push(e.message))
    for (const [mode,expected] of [['link','3.641'],['topo','440'],['kv','21.57']]) {
      const url = pathToFileURL(path.join(__dirname,'lab.html'))
      url.search = mode
      await page.goto(url.href)
      const save = name => page.locator('main').screenshot({
        path:path.resolve(__dirname,'../images',name+'.png')
      })
      assert((await page.locator('#out').innerText()).includes(expected))
      const checkRows=async width=>{
        await page.setViewportSize({width,height:960})
        const issues=await page.evaluate(()=>{
          const result=[]
          for(const row of document.querySelectorAll('.plots, .stats, .settings')){
            const columns=getComputedStyle(row).gridTemplateColumns.split(' ').length
            if(columns>(innerWidth<=500?1:2))result.push(row.className)
          }
          for(const row of document.querySelectorAll('#out section+section, .settings+.settings')){
            if(getComputedStyle(row).borderTopStyle!=='dashed')result.push('missing divider')
          }
          for(const plot of document.querySelectorAll('.plots svg')){
            const ticks=Array.from(plot.querySelectorAll('text[y="187"]'),t=>t.getBBox())
            if(ticks.some((t,i)=>i && ticks[i-1].x+ticks[i-1].width>=t.x))
              result.push('overlapping axis labels')
          }
          if(document.documentElement.scrollWidth>innerWidth)result.push('horizontal overflow')
          return result
        })
        assert.deepEqual(issues,[],mode+' layout at '+width+' '+issues.join(', '))
      }
      for(const width of [1440,375,840])await checkRows(width)
      await save('lab-'+mode)
      // Keep the examples in the text tied to the actual widgets.
      const output=()=>page.locator('#out').innerText()
      const select=i=>page.locator('select').nth(i)
      const slide=async(field,index)=>{
        await page.locator('#field-'+field+' input').evaluate((el,n)=>{
          el.value=n
          el.dispatchEvent(new Event('input'))
        },index)
      }
      if (mode==='link') {
        await select(0).selectOption({index:1})
        await slide(9,0) // One AXI channel
        assert.match(await output(),/AXI 理想上限 64 GB/)
        await slide(10,3)
        assert.match(await output(),/1.049 ms/)
        await slide(9,1)
        assert.match(await output(),/瓶颈为 D2D。逐段理论上限 96 GB/)
        assert.match(await output(),/114.39 μs/)
        await slide(12,1)
        assert.match(await output(),/瓶颈为 I\/O Die/)
        await slide(10,1) // UCIe at 32 GB/s
        assert.match(await output(),/Gen5 路径最多 32 GB/)
        assert.match(await output(),/CXL.mem 路径最多 32 GB/)
      }
      if (mode==='topo') {
        const round=page.locator('.round')
        for(const expected of ['8.541 ms','19.523 ms','7.86 GB/s','3.44 GB/s'])
          assert((await round.innerText()).includes(expected))
        assert.equal(await round.locator('svg').count(),2)
        await slide(2,1)
        assert(!(await round.innerText()).includes('19.523 ms'))
        await slide(2,2)
        const matrices=page.locator('.matrix')
        assert.equal(await matrices.count(),2)
        for(const [i,labels] of [[0,['7.8571']],[1,['13.75','3.4375']]]){
          const item=matrices.nth(i)
          assert.equal(await item.locator('[role="img"]').count(),64)
          for(const x of labels)assert(await item.locator('[title*="· '+x+' GB/s"]').count()>0)
        }
        assert.match(await output(),/3 跳.*0.8745 μs/)
        await select(0).selectOption({index:4})
        await select(1).selectOption({index:2})
        assert.match(await output(),/0 → A → 7/)
        await select(0).selectOption({index:5})
        assert.match(await output(),/0 → A → B → 7/)
        assert.match(await output(),/64 MB 需 1.22 ms/)
        await select(1).selectOption({index:6})
        assert.match(await output(),/64 MB 需 3.66 ms/)
        assert.match(await output(),/18.33 GB/)
        await slide(5,2)
        assert.match(await output(),/3 跳.*2.3745 μs/)
        await select(0).selectOption({index:1})
        assert.match(await output(),/11 × x16 = 176 Lane/)
        await select(1).selectOption({index:8})
        assert.match(await output(),/18.33 GB/)
        await select(1).selectOption({index:9})
        assert.match(await output(),/27.5 GB/)
      }
      if (mode==='kv') {
        assert.match(await output(),/只用 HBM 可放 73,584/)
        const pair=page.locator('#out .plots').first()
        assert.deepEqual(await pair.locator('h4').allTextContents(),
          ['上下文 → 驻留容量 (GB)','上下文 → TPOT (ms，平移对数轴)'])
        assert.equal(await page.locator('#out .plots').nth(1).locator('svg').count(),2)
        const ends=await page.locator('.timeline svg').evaluateAll(plots=>plots.map(plot=>
          [plot.querySelector('line').x1.baseVal.value,plot.lastElementChild.textContent]))
        assert.equal(ends.length,4)
        for(const [i,t] of [30.297,21.574,22.647,22.367].entries()){
          assert.equal(ends[i][1],ends[0][1])
          assert(Math.abs((ends[i][0]-41)/300-t/30.297)<0.0001)
        }
        for (const label of ['30.297 ms','22.647 ms','22.367 ms','400 MB'])
          assert((await output()).includes(label))
        for (const tab of [1,2]) {
          await page.locator('nav button').nth(tab).click()
          if(tab===1)assert.equal(await pair.locator('svg').count(),2)
          for(const width of [1440,375,840])await checkRows(width)
        }
        assert.match(await page.locator('#out').innerText(),/Batch 6/)
        await save('lab-service')
        for(const [index,time] of [[2,'30.3 ms'],[3,'22.37 ms'],[5,'22.65 ms']]){
          await select(1).selectOption({index})
          assert((await output()).includes(time))
        }
        for(const i of [2,3]){
          await slide(4,i)
          assert((await output()).includes('17.17 ms'))
        }
      }
    }
    assert.deepEqual(errors,[])
  } finally {
    await browser.close()
  }
}
exportLabs().catch(e=>{console.error(e);process.exitCode=1})
