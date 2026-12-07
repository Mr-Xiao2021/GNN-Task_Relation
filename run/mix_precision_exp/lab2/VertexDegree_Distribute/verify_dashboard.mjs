/** Offline browser acceptance test. Uses installed Chromium; no npm/CDN needed.
 * All temporary profiles, screenshots and test outputs stay beside this file.
 * Run: node run/mix_precision_exp/lab2/VertexDegree_Distribute/verify_dashboard.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';

const directory = path.dirname(fileURLToPath(import.meta.url));
const scratch = path.join(directory, '.browser-check');
const downloads = path.join(scratch, 'downloads');
for (const p of [scratch, downloads, path.join(scratch, 'tmp')]) fs.mkdirSync(p, {recursive: true});
const binary = process.env.DEGREE_CHROMIUM || '/home/xxr/.cache/ms-playwright/chromium_headless_shell-1234/chrome-headless-shell-linux64/chrome-headless-shell';
const browser = spawn(binary, [
  '--headless', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
  '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
  '--remote-debugging-pipe', '--hide-scrollbars',
  `--user-data-dir=${path.join(scratch, 'profile')}`,
  `--disk-cache-dir=${path.join(scratch, 'cache')}`,
  `--crash-dumps-dir=${path.join(scratch, 'crashes')}`,
], {
  env: {...process.env, TMPDIR: path.join(scratch, 'tmp'),
    XDG_CONFIG_HOME: path.join(scratch, 'config'), XDG_CACHE_HOME: path.join(scratch, 'cache')},
  stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'],
});
let sequence = 0, incoming = '', stderr = '', exited = false;
const pending = new Map(), errors = [], checks = [];
browser.stderr.on('data', chunk => { stderr += chunk; });
for (const stream of [browser.stdio[3],browser.stdio[4]])
  stream.on('error', error => {stderr += `\nCDP pipe: ${error.message}\n`;});
browser.stdio[4].on('data', chunk => {
  incoming += chunk.toString();
  let boundary;
  while ((boundary = incoming.indexOf('\0')) !== -1) {
    const raw = incoming.slice(0, boundary); incoming = incoming.slice(boundary + 1);
    if (!raw) continue;
    const msg = JSON.parse(raw);
    if (msg.id && pending.has(msg.id)) {
      const record = pending.get(msg.id); pending.delete(msg.id); clearTimeout(record.timer);
      if (msg.error) record.reject(new Error(JSON.stringify(msg.error))); else record.resolve(msg.result);
    } else if (msg.method === 'Runtime.exceptionThrown' ||
               (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error')) {
      errors.push(msg);
    }
  }
});
browser.on('exit', (code, signal) => {
  exited = true;
  for (const record of pending.values()) {
    clearTimeout(record.timer); record.reject(new Error(`Browser exited: ${code}/${signal}\n${stderr}`));
  }
  pending.clear();
});
function call(method, params = {}, sessionId) {
  if (exited) return Promise.reject(new Error(`Browser already exited\n${stderr}`));
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    const timer = setTimeout(() => {
      pending.delete(id); reject(new Error(`CDP timeout: ${method}\n${stderr}`));
    }, 20000);
    pending.set(id, {resolve, reject, timer});
    browser.stdio[3].write(JSON.stringify({id, method, params, ...(sessionId ? {sessionId} : {})}) + '\0');
  });
}
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
let session;
async function evaluate(expression) {
  const value = await call('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true}, session);
  if (value.exceptionDetails) throw new Error(JSON.stringify(value.exceptionDetails));
  return value.result.value;
}
function expectedCount(graph, metric, lower, upper) {
  return graph.metrics[metric].histogram.reduce((sum, [degree, count]) =>
    sum + (degree >= lower && degree <= upper ? count : 0), 0);
}
async function screenshot(filename) {
  const metrics = await call('Page.getLayoutMetrics', {}, session);
  const size = metrics.cssContentSize;
  const shot = await call('Page.captureScreenshot', {format:'png', captureBeyondViewport: true,
    clip:{x:0,y:0,width:size.width,height:size.height,scale:1}}, session);
  fs.writeFileSync(path.join(directory, filename), Buffer.from(shot.data, 'base64'));
}
async function waitFor(expression) {
  for (let i = 0; i < 100; i++) {
    if (await evaluate(expression)) return;
    await pause(50);
  }
  throw new Error(`Timed out waiting for ${expression}`);
}
async function mouse(type, x, y, button = 'none', buttons = 0) {
  await call('Input.dispatchMouseEvent', {type, x, y, button, buttons,
    ...(type !== 'mouseMoved' ? {clickCount: 1} : {})}, session);
}
async function box(selector) {
  return evaluate(`(()=>{const el=document.querySelector(${JSON.stringify(selector)});if(!el)throw Error('Missing control');
    const r=el.getBoundingClientRect();return {x:r.x,y:r.y,width:r.width,height:r.height,cx:r.x+r.width/2,cy:r.y+r.height/2}})()`);
}
async function click(selector) {
  await evaluate(`document.querySelector(${JSON.stringify(selector)}).scrollIntoView({block:'center'});true`);
  const p=await box(selector);
  await mouse('mouseMoved',p.cx,p.cy);
  await mouse('mousePressed',p.cx,p.cy,'left',1);
  await mouse('mouseReleased',p.cx,p.cy,'left',0);
}
function parseQuotedCSV(text) {
  return text.trim().split(/\r?\n/).map(line=>[...line.matchAll(/"((?:[^"]|"")*)"/g)]
    .map(match=>match[1].replaceAll('""','"')));
}
const report = {browser: binary, offline: true, checks, browser_errors: errors};
try {
  const version = await call('Browser.getVersion');
  report.browser_version = version.product;
  if (process.argv.includes('--probe')) {
    console.log(JSON.stringify({browser: version.product, status: 'CDP ready'}));
  } else {
    const data = JSON.parse(fs.readFileSync(path.join(directory, 'data.json'), 'utf8'));
    const target = await call('Target.createTarget', {url: 'about:blank'});
    const attached = await call('Target.attachToTarget', {targetId: target.targetId, flatten: true});
    session = attached.sessionId;
    await call('Runtime.enable', {}, session);
    await call('Page.enable', {}, session);
    await call('Emulation.setDeviceMetricsOverride', {width:1440, height:1100, deviceScaleFactor:1, mobile:false}, session);
    await call('Browser.setDownloadBehavior', {behavior:'allow', downloadPath:downloads, eventsEnabled:true});
    await call('Page.navigate', {url:pathToFileURL(path.join(directory, 'index.html')).href}, session);
    await waitFor('document.readyState === "complete" && !!window.degreeDashboard');
    for (const scope of ['datasets', 'tasks']) {
      for (const metric of ['neighbors', 'endpoint']) {
        await evaluate(`degreeDashboard.setScope(${JSON.stringify(scope)});degreeDashboard.setMetric(${JSON.stringify(metric)});true`);
        const graphs = data.graphs.filter(g => g.scope === scope);
        assert.equal((await evaluate('degreeDashboard.getSelections()')).length, graphs.length);
        for (const graph of graphs) {
          const max = graph.metrics[metric].max_degree;
          const present = new Set(graph.metrics[metric].histogram.filter(pair=>pair[1]>0).map(pair=>pair[0]));
          const absent = Array.from({length:max+1}, (_,i)=>i).find(i=>!present.has(i));
          const intervals = [[0,max],[0,Math.min(25,max)],[0,0],[max,max],[-5,max+7]];
          if (absent !== undefined) intervals.push([absent,absent]);
          for (const [lower,upper] of intervals) {
            await evaluate(`degreeDashboard.setRange(${JSON.stringify(graph.id)},${lower},${upper});true`);
            const selection = (await evaluate('degreeDashboard.getSelections()')).find(r=>r.graph_id===graph.id);
            assert(selection, graph.id);
            assert(selection.lower >= 0 && selection.upper <= max && selection.lower <= selection.upper);
            const count = expectedCount(graph,metric,selection.lower,selection.upper);
            assert.equal(selection.count,count,`${scope}/${metric}/${graph.id}/[${lower},${upper}]`);
            assert(Math.abs(selection.percent - 100*count/graph.node_count)<1e-6);
            checks.push({kind:'exact_interval',scope,metric,graph:graph.id,
              requested:[lower,upper],actual:[selection.lower,selection.upper],count});
          }
        }
      }
    }
    await evaluate(`degreeDashboard.setScope('datasets');degreeDashboard.setMetric('neighbors');true`);
    for (const graph of data.graphs.filter(g=>g.scope==='datasets'))
      await evaluate(`degreeDashboard.setRange(${JSON.stringify(graph.id)},0,${Math.min(25,graph.metrics.neighbors.max_degree)});true`);
    await pause(200);
    const graph = data.graphs.find(g=>g.scope==='datasets');
    const card=`[data-graph-id="${graph.id}"]`;
    await evaluate(`document.querySelector(${JSON.stringify(card)}).scrollIntoView({block:'center'});true`);
    let before=(await evaluate('degreeDashboard.getSelections()')).find(r=>r.graph_id===graph.id);
    let handle=await box(`${card} [data-role="brush-handle-upper"] rect`);
    const chart=await box(`${card} svg.degree-chart`);
    // Actual trusted pointer events shrink the initial [0,25] interval.
    await mouse('mouseMoved',handle.cx,handle.cy);
    await mouse('mousePressed',handle.cx,handle.cy,'left',1);
    for(let step=1;step<=8;step++) await mouse('mouseMoved',handle.cx-step*chart.width*.012,handle.cy,'left',1);
    await mouse('mouseReleased',handle.cx-8*chart.width*.012,handle.cy,'left',0);
    let after=(await evaluate('degreeDashboard.getSelections()')).find(r=>r.graph_id===graph.id);
    assert(after.upper<before.upper && after.upper>after.lower,'Upper handle did not change interval');
    assert.equal(after.count,expectedCount(graph,'neighbors',after.lower,after.upper));
    const display=await evaluate(`(()=>{const c=document.querySelector(${JSON.stringify(card)});return {
      lower:c.querySelector('.number-lo').value,upper:c.querySelector('.number-hi').value,
      sliderLower:c.querySelector('.range-lo').value,sliderUpper:c.querySelector('.range-hi').value,
      banner:c.querySelector('.selection-banner').getAttribute('aria-label')}})()`);
    assert.equal(Number(display.lower),after.lower);assert.equal(Number(display.upper),after.upper);
    assert.equal(Number(display.sliderLower),after.lower);assert.equal(Number(display.sliderUpper),after.upper);
    assert(display.banner.includes(String(after.count)));
    checks.push({kind:'real_pointer_upper_handle',before,after,display});
    // Translate the selected interval without changing its width.
    await evaluate(`degreeDashboard.setRange(${JSON.stringify(graph.id)},3,10);true`);
    before=(await evaluate('degreeDashboard.getSelections()')).find(r=>r.graph_id===graph.id);
    const selection=await box(`${card} .selection-hit`);
    const moveY=selection.y+selection.height*.12;
    await mouse('mouseMoved',selection.cx,moveY);
    await mouse('mousePressed',selection.cx,moveY,'left',1);
    for(let step=1;step<=6;step++) await mouse('mouseMoved',selection.cx+step*5,moveY,'left',1);
    await mouse('mouseReleased',selection.cx+30,moveY,'left',0);
    after=(await evaluate('degreeDashboard.getSelections()')).find(r=>r.graph_id===graph.id);
    assert(after.lower>before.lower,'Brush translation did not move');
    assert.equal(after.upper-after.lower,before.upper-before.lower);
    assert.equal(after.count,expectedCount(graph,'neighbors',after.lower,after.upper));
    checks.push({kind:'real_pointer_translate_selection',before,after});
    // Native range keyboard behavior and numeric control stay in sync.
    await evaluate(`degreeDashboard.setRange(${JSON.stringify(graph.id)},0,25);document.querySelector(${JSON.stringify(card+' .range-hi')}).focus();true`);
    for(const type of ['keyDown','keyUp']) await call('Input.dispatchKeyEvent',{
      type,key:'ArrowRight',code:'ArrowRight',windowsVirtualKeyCode:39,nativeVirtualKeyCode:39},session);
    after=(await evaluate('degreeDashboard.getSelections()')).find(r=>r.graph_id===graph.id);
    assert.equal(after.upper,26,'Range keyboard ArrowRight');
    checks.push({kind:'native_range_keyboard',upper:after.upper});
    await click(`${card} .number-hi`);
    await call('Input.dispatchKeyEvent',{type:'keyDown',modifiers:2,key:'a',code:'KeyA',windowsVirtualKeyCode:65},session);
    await call('Input.dispatchKeyEvent',{type:'keyUp',modifiers:2,key:'a',code:'KeyA',windowsVirtualKeyCode:65},session);
    await call('Input.insertText',{text:'12'},session);
    after=(await evaluate('degreeDashboard.getSelections()')).find(r=>r.graph_id===graph.id);
    assert.equal(after.upper,12,'Numeric upper endpoint');
    assert.equal(after.count,expectedCount(graph,'neighbors',0,12));
    checks.push({kind:'native_numeric_input',selection:after});
    // Observe the generated Blob while allowing the actual download to proceed.
    await evaluate(`window.__degreeExports=[];window.__degreeExportNames=[];
      {const old=URL.createObjectURL;URL.createObjectURL=function(blob){
        window.__degreeExports.push(blob.arrayBuffer().then(buffer=>({
          bom:Array.from(new Uint8Array(buffer).slice(0,3)),mime:blob.type,
          text:new TextDecoder().decode(buffer)})));return old.call(this,blob);};
       const click=HTMLAnchorElement.prototype.click;HTMLAnchorElement.prototype.click=function(){
        if(this.download)window.__degreeExportNames.push(this.download);return click.call(this);};}true`);
    await click(`${card} .export`);
    await click('#exportSummary');
    const exported=await evaluate('Promise.all(window.__degreeExports)');
    const names=await evaluate('window.__degreeExportNames');
    assert.equal(exported.length,2);assert.equal(names.length,2);
    for(const item of exported) assert.deepEqual(item.bom,[239,187,191],'CSV UTF-8 BOM');
    const intervalRows=parseQuotedCSV(exported[0].text);
    assert.equal(intervalRows.length,14);
    let total=0;
    for(const row of intervalRows.slice(1)){
      const degree=Number(row[3]), count=Number(row[4]);total+=count;
      assert.equal(count,expectedCount(graph,'neighbors',degree,degree));
    }
    assert.equal(total,after.count);
    const summaryRows=parseQuotedCSV(exported[1].text);
    const selections=await evaluate('degreeDashboard.getSelections()');
    assert.equal(summaryRows.length,selections.length+1);
    for(const row of summaryRows.slice(1)){
      const actual=selections.find(r=>r.name===row[0]);assert(actual);
      assert.equal(Number(row[3]),actual.lower);assert.equal(Number(row[4]),actual.upper);
      assert.equal(Number(row[5]),actual.count);assert.equal(Number(row[6]),actual.total);
    }
    checks.push({kind:'csv_exports',names,interval_rows:intervalRows.length-1,interval_count:total,
      summary_rows:summaryRows.length-1,bom:true});
    await evaluate(`document.getElementById('globalThreshold').value='10';true`);
    await click('#applyThreshold');
    for(const selected of await evaluate('degreeDashboard.getSelections()')){
      const source=data.graphs.find(g=>g.id===selected.graph_id);
      assert.equal(selected.lower,0);assert.equal(selected.upper,10);
      assert.equal(selected.count,expectedCount(source,'neighbors',0,10));
    }
    checks.push({kind:'global_threshold',upper:10,graphs:4});
    await click('#logX');await click('#logY');
    for(const selected of await evaluate('degreeDashboard.getSelections()')){
      const source=data.graphs.find(g=>g.id===selected.graph_id);
      assert.equal(selected.count,expectedCount(source,'neighbors',selected.lower,selected.upper));
    }
    checks.push({kind:'axis_toggles_preserve_counts'});
    // Restore the delivered default view for screenshots.
    await click('#logX');await click('#logY');
    await evaluate(`document.getElementById('globalThreshold').value='25';true`);
    await click('#applyThreshold');
    await evaluate('window.scrollTo(0,0);true');
    await screenshot('preview.png');
    const desktop = await evaluate('({width:innerWidth,scrollWidth:document.documentElement.scrollWidth})');
    assert(desktop.scrollWidth <= desktop.width, 'Desktop horizontal overflow');
    checks.push({kind:'responsive',viewport:'desktop',...desktop});
    await call('Emulation.setDeviceMetricsOverride', {width:390,height:1000,deviceScaleFactor:1,mobile:true}, session);
    await pause(200);
    const mobile = await evaluate('({width:innerWidth,scrollWidth:document.documentElement.scrollWidth})');
    assert(mobile.scrollWidth <= mobile.width, 'Mobile horizontal overflow');
    await screenshot('mobile_preview.png');
    checks.push({kind:'responsive',viewport:'mobile',...mobile});
    assert.equal(errors.length,0,'Browser console/runtime errors');
    report.status='passed';
    console.log(JSON.stringify({status:report.status,checks:checks.length,browser:version.product}));
  }
} catch (error) {
  report.status='failed'; report.error=String(error.stack || error); report.browser_stderr=stderr;
  console.error(report.error); process.exitCode=1;
} finally {
  if (!process.argv.includes('--probe')) fs.writeFileSync(path.join(directory,'browser_validation.json'),JSON.stringify(report,null,2)+'\n');
  try { await call('Browser.close'); } catch {}
  if (browser.exitCode === null) browser.kill('SIGTERM');
}
