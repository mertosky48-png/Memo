"""Build everything into OUT: geo, animations, textures and the Blockbench project."""
import sys, time, os
from concurrent.futures import ThreadPoolExecutor
from kb import shape, export, atlas, paint
from kb.core import cull_hidden
from build_anim import bake_all
def build(out, with_tex=True):
    os.makedirs(out, exist_ok=True); t = time.time()
    m = shape.build(); cull_hidden(m); isl, s, u = atlas.pack(m)
    anims = bake_all(m)
    tex = []
    if with_tex: ims = paint.Painter(m, isl, s).run().images()
    for k in ('', '_emissive', '_charge_emissive', '_wing_emissive'):
        f = f'{out}/karaboran{k}.png'
        if with_tex: open(f, 'wb').write(paint.png_bytes(ims[k]))
        tex.append((f'karaboran{k}.png', open(f, 'rb').read()))
    export.dump_geo(export.geo_json(m), f'{out}/karaboran.geo.json')
    export.dump_anim(export.anim_json(anims), f'{out}/karaboran.animation.json')
    export.write_json(export.bbmodel(m, anims, tex), f'{out}/karaboran.bbmodel')
    for f in sorted(os.listdir(out)): print(f'{os.path.getsize(out + "/" + f):>10,}  {f}')
    print(f'{len(m.bones)} bones, {sum(1 for _ in m.boxes)} cubes, {len(anims)} animations, atlas {u*100:.0f}% full at {s:.2f} px/unit, {time.time()-t:.1f}s')
    return m, anims
if __name__ == '__main__': build(sys.argv[1], '--no-tex' not in sys.argv)
