// Draws the exported geo.json + animation.json with GeckoLib 4 conventions (X flip, ZYX, Catmull-Rom).
import * as THREE from 'three';
const D = Math.PI / 180;
const VS = `attribute vec2 uvp; varying vec2 vUv; varying vec3 vN; varying vec3 vW; attribute float flat01; varying float vFlat;
void main(){ vUv=uvp; vFlat=flat01; vN=normalize(mat3(modelMatrix)*normal); vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`;
const FS = `precision highp float; varying vec2 vUv; varying vec3 vN; varying vec3 vW; varying float vFlat;
uniform sampler2D base,eN,eC,eW; uniform vec3 glow; uniform vec3 cam; uniform vec3 l0,l1; uniform float amb; uniform vec3 fogC; uniform vec2 fogR; uniform float beauty; uniform vec3 rim;
void main(){ vec4 c=texture2D(base,vUv); if(c.a<.1) discard; vec3 n=normalize(vN); vec3 v=normalize(cam-vW);
 if(vFlat>.5 && dot(n,v)<0.) n=-n;
 float li=min(1.,(max(0.,dot(l0,n))+max(0.,dot(l1,n)))*(1.-amb)+amb);
 vec3 o=c.rgb*li;
 if(beauty>0.){ o=c.rgb*mix(vec3(li),vec3(.30,.34,.46)+vec3(1.12,1.0,.92)*max(0.,dot(l0,n))+vec3(.10,.16,.34)*max(0.,dot(l1,n)),beauty); o+=rim*pow(1.-max(0.,dot(n,v)),3.)*.35*beauty*(vFlat>.5?.4:1.); }
 vec4 e=texture2D(eN,vUv); o=mix(o,e.rgb,e.a*glow.x); e=texture2D(eC,vUv); o=mix(o,e.rgb,e.a*glow.y); e=texture2D(eW,vUv); o=mix(o,e.rgb,e.a*glow.z);
 float f=smoothstep(fogR.x,fogR.y,length(cam-vW)); o=mix(o,fogC,f*beauty);
 gl_FragColor=vec4(o,1.); }`;
let renderer, bones = {}, order = [], root, mat, anims = {}, scene, geoInfo;
const cv = document.getElementById('c');

function tex(url) { return new Promise(r => { if (!url) { const t = new THREE.DataTexture(new Uint8Array(4), 1, 1); t.needsUpdate = true; return r(t); }
  new THREE.TextureLoader().load(url, t => { t.magFilter = t.minFilter = THREE.NearestFilter; t.generateMipmaps = false; t.flipY = false; t.colorSpace = THREE.NoColorSpace; t.needsUpdate = true; r(t); }); }); }

window.initScene = async (job) => {
  renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, preserveDrawingBuffer: true });
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace; renderer.autoClear = false; renderer.setPixelRatio(1);
  const geo = await (await fetch(job.geo)).json(); const g = geo['minecraft:geometry'][0];
  if (job.anim) anims = (await (await fetch(job.anim)).json()).animations;
  const [b, n, c, w] = await Promise.all([tex(job.base), tex(job.emissive), tex(job.charge), tex(job.wing)]);
  mat = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, side: THREE.DoubleSide, uniforms: {
    base: { value: b }, eN: { value: n }, eC: { value: c }, eW: { value: w }, glow: { value: new THREE.Vector3(1, 0, 0) }, cam: { value: new THREE.Vector3() },
    l0: { value: new THREE.Vector3(.2, 1, -.7).normalize() }, l1: { value: new THREE.Vector3(-.2, 1, .7).normalize() }, amb: { value: .4 },
    fogC: { value: new THREE.Color(0x10131f) }, fogR: { value: new THREE.Vector2(1e5, 2e5) }, beauty: { value: 0 }, rim: { value: new THREE.Color(0x4a5f9c) } } });
  scene = new THREE.Scene(); root = new THREE.Group(); scene.add(root);
  const TW = g.description.texture_width, TH = g.description.texture_height; let cubes = 0, quads = 0;
  for (const bo of g.bones) {
    const p = [-bo.pivot[0], bo.pivot[1], bo.pivot[2]], r = bo.rotation || [0, 0, 0]; const node = new THREE.Group(); node.name = bo.name;
    const par = bo.parent ? bones[bo.parent] : null; if (bo.parent && !par) throw new Error('parent after child ' + bo.name);
    const pp = par ? par.p : [0, 0, 0]; const base = new THREE.Vector3(p[0] - pp[0], p[1] - pp[1], p[2] - pp[2]);
    node.position.copy(base); node.rotation.set(-r[0] * D, -r[1] * D, r[2] * D, 'ZYX'); (par ? par.node : root).add(node);
    bones[bo.name] = { node, p, base, rest: [-r[0] * D, -r[1] * D, r[2] * D] }; order.push(bo.name);
    if (!bo.cubes) continue;
    const P = [], N = [], U = [], F = [], I = [];
    for (const q of bo.cubes) { cubes++;
      const s = q.size, o = [-(q.origin[0] + s[0]) - p[0], q.origin[1] - p[1], q.origin[2] - p[2]];
      const x0 = o[0], y0 = o[1], z0 = o[2], x1 = x0 + s[0], y1 = y0 + s[1], z1 = z0 + s[2];
      let M = new THREE.Matrix4(); if (q.rotation) { const pv = [-q.pivot[0] - p[0], q.pivot[1] - p[1], q.pivot[2] - p[2]];
        M.makeTranslation(...pv).multiply(new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(-q.rotation[0] * D, -q.rotation[1] * D, q.rotation[2] * D, 'ZYX'))).multiply(new THREE.Matrix4().makeTranslation(-pv[0], -pv[1], -pv[2])); }
      const V = { blb: [x0, y0, z0], brb: [x0, y0, z1], tlb: [x0, y1, z0], trb: [x0, y1, z1], tlf: [x1, y1, z0], trf: [x1, y1, z1], blf: [x1, y0, z0], brf: [x1, y0, z1] };
      const Q = { west: ['trb', 'tlb', 'blb', 'brb', -1, 0, 0], east: ['tlf', 'trf', 'brf', 'blf', 1, 0, 0], north: ['tlb', 'tlf', 'blf', 'blb', 0, 0, -1], south: ['trf', 'trb', 'brb', 'brf', 0, 0, 1], up: ['trb', 'trf', 'tlf', 'tlb', 0, 1, 0], down: ['blb', 'blf', 'brf', 'brb', 0, -1, 0] };
      const nm = new THREE.Matrix3().setFromMatrix4(M);
      for (const f in Q) { const uv = q.uv[f]; if (!uv) continue; quads++;
        const d = Q[f], u = uv.uv[0], v = uv.uv[1], uu = u + uv.uv_size[0], vv = v + uv.uv_size[1]; const T = [[uu, v], [u, v], [u, vv], [uu, vv]];
        const k = P.length / 3; const n = new THREE.Vector3(d[4], d[5], d[6]).applyMatrix3(nm).normalize(); const fl = (f == 'up' || f == 'down') ? s[1] == 0 : (f == 'north' || f == 'south') ? s[2] == 0 : s[0] == 0;
        for (let i = 0; i < 4; i++) { const vv3 = new THREE.Vector3(...V[d[i]]).applyMatrix4(M); P.push(vv3.x, vv3.y, vv3.z); N.push(n.x, n.y, n.z); U.push(T[i][0] / TW, T[i][1] / TH); F.push(fl ? 1 : 0); }
        I.push(k, k + 1, k + 2, k, k + 2, k + 3); } }
    const bg = new THREE.BufferGeometry(); bg.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); bg.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); bg.setAttribute('uvp', new THREE.Float32BufferAttribute(U, 2)); bg.setAttribute('flat01', new THREE.Float32BufferAttribute(F, 1)); bg.setIndex(I);
    const mesh = new THREE.Mesh(bg, mat); mesh.frustumCulled = false; node.add(mesh);
  }
  geoInfo = { bones: g.bones.length, cubes, quads, animations: Object.keys(anims).length }; return geoInfo;
};

function chan(ch, t, dflt) { // GeckoLib 4.9 evaluation
  if (ch === undefined) return null; if (typeof ch === 'number') return [ch, ch, ch]; if (Array.isArray(ch)) return ch;
  if (!ch._k) { const k = Object.keys(ch).map(x => { const e = ch[x]; return [parseFloat(x), Array.isArray(e) ? e : (e.post ? (e.post.vector || e.post) : e.vector), e.lerp_mode === 'catmullrom' || e.easing === 'catmullrom']; }); Object.defineProperty(ch, '_k', { value: k }); }
  const k = ch._k; if (t <= k[0][0]) return k[0][1]; const n = k.length; if (t >= k[n - 1][0]) return k[n - 1][1];
  let i = 1; while (k[i][0] <= t) i++; const a = k[i - 1], b = k[i], d = (t - a[0]) / (b[0] - a[0]); if (!b[2]) return a[1].map((x, j) => x + (b[1][j] - x) * d);
  const p0 = i < 2 ? a[1] : k[i - 2][1], p3 = i + 1 >= n ? b[1] : k[i + 1][1];
  return a[1].map((p1, j) => { const p2 = b[1][j]; return .5 * (2 * p1 + (p2 - p0[j]) * d + (2 * p0[j] - 5 * p1 + 4 * p2 - p3[j]) * d * d + (3 * p1 - p0[j] - 3 * p2 + p3[j]) * d * d * d); });
}
function pose(layers) {
  for (const n of order) { const b = bones[n]; b.node.position.copy(b.base); b.node.rotation.set(b.rest[0], b.rest[1], b.rest[2], 'ZYX'); b.node.scale.set(1, 1, 1); }
  for (const [name, t] of layers) { const a = anims[name]; if (!a) throw new Error('no animation ' + name);
    for (const bn in a.bones) { const b = bones[bn]; if (!b) throw new Error('no bone ' + bn); const c = a.bones[bn]; const r = chan(c.rotation, t), p = chan(c.position, t), s = chan(c.scale, t);
      if (r) b.node.rotation.set(b.rest[0] - r[0] * D, b.rest[1] - r[1] * D, b.rest[2] + r[2] * D, 'ZYX'); if (p) b.node.position.set(b.base.x - p[0], b.base.y + p[1], b.base.z + p[2]); if (s) b.node.scale.set(s[0] || 1e-5, s[1] || 1e-5, s[2] || 1e-5); } }
}
function backdrop(bg) { const c = document.createElement('canvas'); c.width = 8; c.height = 256; const x = c.getContext('2d'); const g = x.createLinearGradient(0, 0, 0, 256); bg.forEach((k, i) => g.addColorStop(i / (bg.length - 1), k)); x.fillStyle = g; x.fillRect(0, 0, 8, 256); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.NoColorSpace; return t; }

window.renderSheet = (S) => {
  const ss = S.ss || 2, cols = S.cols || S.cells.length, rows = Math.ceil(S.cells.length / cols), W = S.w, H = S.h;
  renderer.setSize(W * cols * ss, H * rows * ss, false); renderer.setScissorTest(true);
  const grid = new THREE.GridHelper(S.gridSize || 1600, (S.gridSize || 1600) / 80, 0x55607a, 0x39415a); const cam = new THREE.PerspectiveCamera(30, W / H, 10, 40000); const mk = [];
  S.cells.forEach((c, i) => { const x = (i % cols) * W * ss, y = (rows - 1 - Math.floor(i / cols)) * H * ss; renderer.setViewport(x, y, W * ss, H * ss); renderer.setScissor(x, y, W * ss, H * ss);
    pose(c.layers || (c.anim ? [[c.anim, c.t || 0]] : [])); if (c.hide) for (const n of order) bones[n].node.visible = !c.hide.some(h => n.toLowerCase().includes(h.toLowerCase())); else for (const n of order) bones[n].node.visible = true;
    const T = new THREE.Vector3(...(c.target || [0, 250, 60])), ya = (c.yaw ?? 30) * D, pi = (c.pitch ?? 10) * D, d = c.dist || 2600; cam.fov = c.fov || 30; cam.aspect = W / H; cam.updateProjectionMatrix();
    cam.position.set(T.x + d * Math.sin(ya) * Math.cos(pi), T.y + d * Math.sin(pi), T.z - d * Math.cos(ya) * Math.cos(pi)); cam.lookAt(T); // yaw 0 = looking at the face, 90 = its right side
    if (c.scaleRoot) root.scale.setScalar(c.scaleRoot); scene.background = c.bg ? (Array.isArray(c.bg) ? backdrop(c.bg) : new THREE.Color(c.bg)) : new THREE.Color(0x8d99ad);
    mat.uniforms.cam.value.copy(cam.position); mat.uniforms.glow.value.set(...(c.glow || [1, 0, 0])); mat.uniforms.beauty.value = c.beauty || 0; if (c.fog) { mat.uniforms.fogC.value.set(c.fog[0]); mat.uniforms.fogR.value.set(c.fog[1], c.fog[2]); } else mat.uniforms.fogR.value.set(1e5, 2e5);
    if (c.light) mat.uniforms.l0.value.set(...c.light).normalize(); else mat.uniforms.l0.value.set(.2, 1, -.7).normalize();
    if (c.grid !== false) scene.add(grid); renderer.clear(); renderer.render(scene, cam); scene.remove(grid); mk.push([c.label || '', (i % cols) * W, Math.floor(i / cols) * H]); });
  const o = document.createElement('canvas'); o.width = W * cols; o.height = H * rows; const x = o.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(cv, 0, 0, o.width, o.height);
  x.font = `${S.font || 13}px sans-serif`; x.textBaseline = 'top'; for (const [l, a, b] of mk) if (l) { x.fillStyle = 'rgba(0,0,0,.6)'; x.fillRect(a, b, x.measureText(l).width + 10, (S.font || 13) + 7); x.fillStyle = '#fff'; x.fillText(l, a + 5, b + 3); }
  return S.jpg ? o.toDataURL('image/jpeg', .9) : o.toDataURL('image/png');
};
window.ready = true;
