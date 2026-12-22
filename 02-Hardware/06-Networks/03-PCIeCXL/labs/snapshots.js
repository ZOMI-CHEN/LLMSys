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
      await save('lab-'+mode)
      // Keep the examples in the text tied to the actual widgets.
      const output=()=>page.locator('#out').innerText()
      const select=i=>page.locator('select').nth(i)
      const slide=async(i,index)=>{
        await page.locator('input').nth(i).evaluate((el,n)=>{
          el.value=n
          el.dispatchEvent(new Event('input'))
        },index)
      }
      if (mode==='link') {
        await select(0).selectOption({index:1})
        await slide(8,0) // One AXI channel
        assert.match(await output(),/AXI 理想上限 64 GB/)
        await slide(9,3)
        assert.match(await output(),/1.049 ms/)
        await slide(8,1)
        assert.match(await output(),/瓶颈为 D2D。原始上限 96 GB/)
        assert.match(await output(),/114.39 μs/)
        await slide(11,1)
        assert.match(await output(),/瓶颈为 I\/O Die/)
        await slide(9,1) // UCIe at 32 GB/s
        assert.match(await output(),/Gen5 路径最多 32 GB/)
        assert.match(await output(),/CXL.mem 路径最多 32 GB/)
      }
      if (mode==='topo') {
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
        await slide(3,2)
        assert.match(await output(),/3 跳.*2.3745 μs/)
        await select(0).selectOption({index:1})
        assert.match(await output(),/10 × x16 = 160 Lane/)
      }
      if (mode==='kv') {
        for (const label of ['30.297 ms','22.647 ms','22.367 ms','400 MB'])
          assert((await output()).includes(label))
        await page.locator('nav button').nth(2).click()
        assert.match(await page.locator('#out').innerText(),/Batch 6/)
        await save('lab-service')
        for(const [index,time] of [[2,'30.3 ms'],[3,'22.37 ms'],[5,'22.65 ms']]){
          await select(1).selectOption({index})
          assert((await output()).includes(time))
        }
        for(const i of [2,3]){
          await slide(2,i)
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
