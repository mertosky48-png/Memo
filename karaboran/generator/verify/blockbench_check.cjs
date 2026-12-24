// Opens karaboran.bbmodel in the real Blockbench (web build) with the official GeckoLib plugin, exports it
// with Blockbench's own codecs and compares the result with the delivered geo/animation files.
// env: BLOCKBENCH_DIR (built source), GECKOLIB_PLUGIN (geckolib.js). usage: node blockbench_check.cjs MODEL_DIR OUT_DIR
const http = require('http'), fs = require('fs'), path = require('path'); const { chromium } = require('playwright');
const [dir, out] = process.argv.slice(2); const BB = process.env.BLOCKBENCH_DIR; const mime = { '.js': 'text/javascript', '.html': 'text/html', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.webmanifest': 'application/json' };
(async () => {
  const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]); const f = u.startsWith('/_m/') ? path.join(dir, u.slice(4)) : u == '/_p.js' ? process.env.GECKOLIB_PLUGIN : path.join(BB, u == '/' ? 'index.html' : u);
    if (!fs.existsSync(f) || fs.statSync(f).isDirectory()) { r.writeHead(404); return r.end(); } r.writeHead(200, { 'content-type': mime[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r); });
  await new Promise(r => srv.listen(0, r)); const base = `http://127.0.0.1:${srv.address().port}`;
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] }); const p = await b.newPage({ viewport: { width: 1600, height: 950 }, deviceScaleFactor: 1 });
  const errs = []; p.on('pageerror', e => errs.push('pageerror: ' + e.message)); p.on('dialog', d => d.accept());
  p.on('console', m => { if (m.type() == 'error' && !/ERR_|Failed to load resource|net::|plugins|CORS|fetch/i.test(m.text())) errs.push('console: ' + m.text().slice(0, 300)); });
  await p.goto(base + '/', { waitUntil: 'domcontentloaded' }); await p.waitForFunction(() => window.Blockbench && Blockbench.setup_successful, null, { timeout: 60000 });
  const info = await p.evaluate(async () => { const c = await (await fetch('/_p.js')).text(); await new Plugin().loadFromFile({ path: 'geckolib.js', name: 'geckolib.js', content: c }, true); while (Dialog.open) Dialog.open.hide(); return { version: Blockbench.version, format: !!Formats.geckolib_model, plugin: Plugins.registered.geckolib?.version }; });
  console.log('Blockbench', info.version, '| GeckoLib plugin', info.plugin, '| format registered', info.format); errs.length = 0;
  const t0 = Date.now();
  const r = await p.evaluate(async () => {
    const boxes = []; const orig = Blockbench.showMessageBox; Blockbench.showMessageBox = function (o, cb) { boxes.push(JSON.stringify({ k: o.translateKey, t: o.title, m: o.message })); return { hide() {} }; };
    const model = await (await fetch('/_m/karaboran.bbmodel')).json(); Codecs.project.load(model, { path: 'karaboran.bbmodel', no_file: true }); await new Promise(r => setTimeout(r, 2500)); Blockbench.showMessageBox = orig;
    Validator.validate(); const w = (Validator.warnings || []).map(x => x.message), e = (Validator.errors || []).map(x => x.message);
    return { format: Format.id, name: Project.name, identifier: Project.model_identifier, bones: Group.all.length, cubes: Cube.all.length, textures: Texture.all.map(t => `${t.name} ${t.width}x${t.height}${t.error ? ' ERROR' : ''}`), animations: Animation.all.length,
      keyframes: Animation.all.reduce((s, a) => s + Object.values(a.animators).reduce((q, n) => q + n.keyframes.length, 0), 0), message_boxes: boxes, warnings: [...new Set(w)].slice(0, 12), warning_count: w.length, errors: e.slice(0, 8), error_count: e.length, locked: Cube.all.filter(c => c.locked).length, orphan: Outliner.root.length };
  });
  r.load_ms = Date.now() - t0; console.log(JSON.stringify(r, null, 1));
  const ex = await p.evaluate(() => ({ geo: Codecs.bedrock.compile({ raw: true }), anim: Format.animation_codec.compileFile(Animation.all) }));
  // ---- compare with the delivered files
  const G = JSON.parse(fs.readFileSync(path.join(dir, 'karaboran.geo.json')))['minecraft:geometry'][0], A = JSON.parse(fs.readFileSync(path.join(dir, 'karaboran.animation.json'))).animations;
  const g2 = ex.geo['minecraft:geometry'][0]; const num = v => typeof v == 'string' ? parseFloat(v) : (v ?? 0); let maxG = 0, miss = [], n = 0;
  const cmp = (a, b, w) => { for (let i = 0; i < Math.max(a?.length || 0, b?.length || 0); i++) { const d = Math.abs(num(a?.[i]) - num(b?.[i])); n++; if (d > maxG) { maxG = d; if (d > 0.01) miss.push(`${w}[${i}] ${a?.[i]} vs ${b?.[i]}`); } } };
  const B2 = Object.fromEntries(g2.bones.map(x => [x.name, x])); for (const x of G.bones) { const y = B2[x.name]; if (!y) { miss.push('missing bone ' + x.name); continue; } if (x.parent !== y.parent) miss.push('parent ' + x.name); cmp(x.pivot, y.pivot, x.name + '.pivot'); cmp(x.rotation || [0, 0, 0], y.rotation || [0, 0, 0], x.name + '.rot');
    if ((x.cubes || []).length !== (y.cubes || []).length) { miss.push('cube count ' + x.name); continue; } (x.cubes || []).forEach((c, i) => { const d = y.cubes[i]; for (const k of ['origin', 'size']) cmp(c[k], d[k], `${x.name}#${i}.${k}`); cmp(c.rotation || [0, 0, 0], d.rotation || [0, 0, 0], `${x.name}#${i}.rot`); if (c.rotation) cmp(c.pivot, d.pivot, `${x.name}#${i}.piv`);
      const f1 = Object.keys(c.uv).sort().join(), f2 = Object.keys(d.uv).sort().join(); if (f1 !== f2) miss.push(`faces ${x.name}#${i} ${f1} vs ${f2}`); else for (const f in c.uv) { cmp(c.uv[f].uv, d.uv[f].uv, 'uv'); cmp(c.uv[f].uv_size, d.uv[f].uv_size, 'uvs'); } }); }
  console.log(`geometry: ${G.bones.length} bones, ${n} numbers compared, max difference ${maxG.toFixed(5)}`); let maxA = 0, k = 0, bad = [];
  const v3 = e => Array.isArray(e) ? e : e.post ? (e.post.vector || e.post) : e.vector; const A2 = ex.anim.animations;
  for (const a in A) { const x = A[a], y = A2[a]; if (!y) { bad.push('missing ' + a); continue; } if (Math.abs(x.animation_length - y.animation_length) > 1e-3 || (x.loop || false) !== (y.loop || false)) bad.push(`header ${a} ${x.loop}/${y.loop}`);
    for (const bn in x.bones) for (const ch in x.bones[bn]) { const p1 = x.bones[bn][ch], p2 = y.bones?.[bn]?.[ch]; if (!p2) { bad.push(`${a} ${bn}.${ch} missing`); continue; } const t1 = Object.keys(p1).map(Number).sort((a, b) => a - b), t2 = Object.keys(p2).map(Number).sort((a, b) => a - b); if (t1.length !== t2.length) { bad.push(`${a} ${bn}.${ch} keys ${t1.length} vs ${t2.length}`); continue; }
        const m1 = new Map(Object.entries(p1).map(([t, e]) => [Number(t), e])), m2 = new Map(Object.entries(p2).map(([t, e]) => [Number(t), e])); t1.forEach((t, i) => { const e1 = m1.get(t), e2 = m2.get(t2[i]); k++; if (Math.abs(t - t2[i]) > 2e-3) bad.push(`time ${a} ${bn} ${t} vs ${t2[i]}`); if ((e2.lerp_mode || e2.easing) !== 'catmullrom') bad.push(`interp ${a} ${bn} ${t}`); const q1 = v3(e1), q2 = v3(e2); for (let j = 0; j < 3; j++) maxA = Math.max(maxA, Math.abs(num(q1[j]) - num(q2[j]))); }); }
    const m1 = Object.keys(x.timeline || {}).length, m2 = Object.keys(y.timeline || {}).length; if (m1 !== m2) bad.push(`timeline ${a} ${m1} vs ${m2}`); }
  console.log(`animation: ${Object.keys(A).length} clips, ${k} keyframes compared, max difference ${maxA.toFixed(5)}`); console.log('mismatches:', miss.concat(bad).slice(0, 12), miss.length + bad.length);
  // ---- import the stand-alone animation file into a fresh copy, like a user would
  const imp = await p.evaluate(async () => { const f = await (await fetch('/_m/karaboran.animation.json')).text(); const before = Animation.all.length; const list = Format.animation_codec.loadFile({ path: 'x.animation.json', content: f }); const s = list.length; const nan = list.filter(a => Object.values(a.animators).some(n => n.keyframes.some(k => k.data_points.some(d => k.channel != 'timeline' && [d.x, d.y, d.z].some(v => isNaN(parseFloat(v))))))).length; list.slice().forEach(a => a.remove(false, false)); return { imported: s, broken: nan, after: Animation.all.length == before }; });
  console.log('import of karaboran.animation.json:', JSON.stringify(imp));
  // ---- screenshots of the real editor
  await p.evaluate(() => { while (Dialog.open) Dialog.open.hide(); Texture.all[0].select(); const pv = Preview.selected; pv.camPers.position.set(-1150, 620, -1500); pv.controls.target.set(0, 270, 30); pv.controls.updateSceneScale?.(); pv.controls.update(); Canvas.updateAll(); }); await p.waitForTimeout(900); await p.screenshot({ path: path.join(out, 'bb_edit.png') });
  await p.evaluate(() => { Modes.options.animate.select(); const a = Animation.all.find(x => x.name.endsWith('alpha_roar')); a.select(); Timeline.setTime(3.6); Animator.preview(); Group.all.find(g => g.name == 'Center_Neck_06').select(); }); await p.waitForTimeout(1200); await p.screenshot({ path: path.join(out, 'bb_animate.png') });
  console.log('page errors:', errs.length, errs.slice(0, 5)); await b.close(); srv.close();
})().catch(e => { console.error('FAILED', e); process.exit(1); });
