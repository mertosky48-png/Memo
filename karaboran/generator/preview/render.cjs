// node render.cjs job.json  -> writes contact sheets. Set THREE_DIR to a three.js package directory.
const http = require('http'), fs = require('fs'), path = require('path'); const { chromium } = require('playwright');
const job = JSON.parse(fs.readFileSync(process.argv[2])); const three = process.env.THREE_DIR; const files = {};
const mime = { '.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.png': 'image/png' };
(async () => {
  const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]); let f = u.startsWith('/three/') ? path.join(three, u.slice(7)) : u.startsWith('/f/') ? files[u] : path.join(__dirname, u);
    if (!f || !fs.existsSync(f)) { r.writeHead(404); return r.end(); } r.writeHead(200, { 'content-type': mime[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r); });
  await new Promise(r => srv.listen(0, r)); const base = `http://127.0.0.1:${srv.address().port}`;
  const J = {}; for (const k of ['geo', 'anim', 'base', 'emissive', 'charge', 'wing']) if (job[k] && fs.existsSync(job[k])) { const u = `/f/${k}${path.extname(job[k])}`; files[u] = job[k]; J[k] = u; }
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] }); const p = await b.newPage();
  p.on('pageerror', e => console.log('PAGE ERROR', e.message)); p.on('console', m => { if (m.type() == 'error') console.log('console', m.text()); });
  await p.goto(base + '/viewer.html'); await p.waitForFunction('window.ready'); console.log(JSON.stringify(await p.evaluate(j => initScene(j), J)));
  for (const s of job.sheets) { const d = await p.evaluate(s => renderSheet(s), s); fs.writeFileSync(s.out, Buffer.from(d.split(',')[1], 'base64')); console.log('wrote', s.out); }
  await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
