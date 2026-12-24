// Renders preview frames of the delivered files. usage: node video.cjs JOB.json PART PARTS   (run the parts in parallel)
const http = require('http'), fs = require('fs'), path = require('path'); const { chromium } = require('playwright');
const job = JSON.parse(fs.readFileSync(process.argv[2])); const part = +process.argv[3], parts = +process.argv[4]; const three = process.env.THREE_DIR; const files = {}; const mime = { '.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.png': 'image/png' };
(async () => {
  const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]); let f = u.startsWith('/three/') ? path.join(three, u.slice(7)) : u.startsWith('/f/') ? files[u] : path.join(__dirname, u); if (!f || !fs.existsSync(f)) { r.writeHead(404); return r.end(); } r.writeHead(200, { 'content-type': mime[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r); });
  await new Promise(r => srv.listen(0, r)); const J = {}; for (const k of ['geo', 'anim', 'base', 'emissive', 'charge', 'wing']) { const u = `/f/${k}${path.extname(job[k])}`; files[u] = job[k]; J[k] = u; }
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] }); const p = await b.newPage(); p.on('pageerror', e => console.log('PAGE ERROR', e.message));
  await p.goto(`http://127.0.0.1:${srv.address().port}/viewer.html`); await p.waitForFunction('window.ready'); await p.evaluate(j => initScene(j), J);
  let n = 0; for (let i = part; i < job.frames.length; i += parts) { const c = job.frames[i]; const d = await p.evaluate(s => renderSheet(s), { w: job.w, h: job.h, cols: 1, cells: [c], ss: job.ss, jpg: true, font: job.font }); fs.writeFileSync(path.join(job.out, `f${String(i).padStart(5, '0')}.jpg`), Buffer.from(d.split(',')[1], 'base64')); n++; }
  console.log(`part ${part}: ${n} frames`); await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
