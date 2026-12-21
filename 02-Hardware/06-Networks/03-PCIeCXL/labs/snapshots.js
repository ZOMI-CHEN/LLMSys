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
      if (mode==='kv') {
        await page.locator('nav button').nth(2).click()
        assert.match(await page.locator('#out').innerText(),/Batch 6/)
        await save('lab-service')
      }
    }
    assert.deepEqual(errors,[])
  } finally {
    await browser.close()
  }
}
exportLabs().catch(e=>{console.error(e);process.exitCode=1})
