"""Exporters: Bedrock/GeckoLib geo.json, animation.json and Blockbench .bbmodel."""
import base64
import json
import os
import numpy as np
from .core import uid, FACES

ID = 'karaboran'


def r4(v):
    v = round(float(v), 4)
    return int(v) if v == int(v) else v


def vec(a):
    return [r4(x) for x in a]


# --------------------------------------------------------------------------- geo.json
def geo_json(model, visible=(100, 60, 24)):
    bones = []
    for b in model.bones:
        o = {'name': b.name}
        if b.parent: o['parent'] = b.parent.name
        o['pivot'] = vec((-b.pivot[0], b.pivot[1], b.pivot[2]))
        if np.abs(b.rot).max() > 1e-6:
            o['rotation'] = vec((-b.rot[0], -b.rot[1], b.rot[2]))
        cubes = []
        for x in b.boxes:
            f, t = x.frm + b.pivot, x.to + b.pivot
            s = t - f
            c = {'origin': vec((-(f[0] + s[0]), f[1], f[2])), 'size': vec(s)}
            if np.abs(x.rot).max() > 1e-6:
                p = x.piv + b.pivot
                c['pivot'] = vec((-p[0], p[1], p[2]))
                c['rotation'] = vec((-x.rot[0], -x.rot[1], x.rot[2]))
            uv = {}
            for face in FACES:
                if face not in x.uv: continue
                u1, v1, u2, v2 = x.uv[face]
                if face in ('up', 'down'):
                    uv[face] = {'uv': vec((u2, v2)), 'uv_size': vec((u1 - u2, v1 - v2))}
                else:
                    uv[face] = {'uv': vec((u1, v1)), 'uv_size': vec((u2 - u1, v2 - v1))}
            c['uv'] = uv
            cubes.append(c)
        if cubes: o['cubes'] = cubes
        bones.append(o)
    return {
        'format_version': '1.12.0',
        'minecraft:geometry': [{
            'description': {
                'identifier': f'geometry.{ID}',
                'texture_width': model.tex, 'texture_height': model.tex,
                'visible_bounds_width': visible[0], 'visible_bounds_height': visible[1],
                'visible_bounds_offset': [0, visible[2], 0]},
            'bones': bones}]}


def dump_geo(obj, path):
    """Readable but compact: one cube per line."""
    g = obj['minecraft:geometry'][0]
    J = lambda o: json.dumps(o, separators=(', ', ': '))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('{\n\t"format_version": "1.12.0",\n\t"minecraft:geometry": [\n\t\t{\n')
        fh.write('\t\t\t"description": ' + J(g['description']) + ',\n\t\t\t"bones": [\n')
        for i, b in enumerate(g['bones']):
            head = {k: v for k, v in b.items() if k != 'cubes'}
            fh.write('\t\t\t\t{' + J(head)[1:-1])
            if 'cubes' in b:
                fh.write(', "cubes": [\n')
                fh.write(',\n'.join('\t\t\t\t\t' + J(c) for c in b['cubes']))
                fh.write('\n\t\t\t\t]')
            fh.write('}' + (',' if i < len(g['bones']) - 1 else '') + '\n')
        fh.write('\t\t\t]\n\t\t}\n\t]\n}\n')


# --------------------------------------------------------------------------- animation.json
def tkey(t):
    s = f'{round(t, 4):.4f}'.rstrip('0')
    return s + '0' if s.endswith('.') else s


def anim_json(anims):
    """anims: ordered list of baked animations (see bake.py). Keys are in file (Bedrock) signs."""
    out = {}
    for a in anims:
        o = {}
        if a['loop'] == 'loop': o['loop'] = True
        elif a['loop'] == 'hold': o['loop'] = 'hold_on_last_frame'
        o['animation_length'] = r4(a['length'])
        bones = {}
        for bone, chans in a['bones'].items():
            bo = {}
            for ch in ('rotation', 'position', 'scale'):
                if ch not in chans: continue
                keys = chans[ch]
                bo[ch] = {tkey(t): {'post': [r4(x) for x in v], 'lerp_mode': 'catmullrom'} for t, v in keys}
            bones[bone] = bo
        o['bones'] = bones
        if a.get('timeline'):
            o['timeline'] = {tkey(t): s for t, s in a['timeline']}
        out[a['id']] = o
    return {'format_version': '1.8.0', 'animations': out, 'geckolib_format_version': 2}


def dump_anim(obj, path):
    J = lambda o: json.dumps(o, separators=(',', ':'))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('{\n"format_version": "1.8.0",\n"animations": {\n')
        items = list(obj['animations'].items())
        for i, (name, a) in enumerate(items):
            fh.write(f'"{name}": {{\n')
            head = {k: v for k, v in a.items() if k not in ('bones',)}
            fh.write('\t' + J(head)[1:-1] + ',\n\t"bones": {\n')
            bl = list(a['bones'].items())
            fh.write(',\n'.join(f'\t\t"{b}": {J(v)}' for b, v in bl))
            fh.write('\n\t}\n}' + (',' if i < len(items) - 1 else '') + '\n')
        fh.write('},\n"geckolib_format_version": 2\n}\n')


# --------------------------------------------------------------------------- bbmodel
PALETTE = {'core': 1, 'wing': 6, 'neck': 3, 'head': 4, 'tail': 5, 'leg': 7, 'fx': 2}


def bone_color(name):
    n = name.lower()
    if n.endswith('_fx'): return 2
    if 'wing' in n or 'sail' in n: return 6
    if 'neck' in n: return 1
    if any(k in n for k in ('head', 'jaw', 'ear', 'crest')): return 4
    if 'tail' in n: return 5
    if any(k in n for k in ('leg', 'foot', 'toe', 'thigh', 'shin', 'ankle')): return 7
    return 0


def bbmodel(model, anims, textures, visible=(100, 60, 24)):
    """textures: list of (file name, png bytes)."""
    elements = []
    tex_uuid = []
    for b in model.bones:
        for i, x in enumerate(b.boxes):
            x.id = uid('cube', b.name, i, x.name)
            f, t = x.frm + b.pivot, x.to + b.pivot
            faces = {}
            for face in FACES:
                if face in x.uv:
                    faces[face] = {'uv': vec(x.uv[face]), 'texture': 0}
                else:
                    faces[face] = {'uv': [0, 0, 0, 0], 'texture': None}
            e = {'name': x.name, 'box_uv': False, 'render_order': 'default', 'locked': False,
                 'allow_mirror_modeling': True, 'from': vec(f), 'to': vec(t), 'autouv': 0,
                 'color': bone_color(b.name), 'origin': vec(x.piv + b.pivot), 'faces': faces,
                 'type': 'cube', 'uuid': x.id}
            if np.abs(x.rot).max() > 1e-6: e['rotation'] = vec(x.rot)
            elements.append(e)

    def group(b):
        g = {'name': b.name, 'origin': vec(b.pivot), 'color': bone_color(b.name), 'uuid': uid('bone', b.name),
             'export': True, 'mirror_uv': False, 'isOpen': b.parent is None or b.parent.parent is None,
             'locked': False, 'visibility': True, 'autouv': 0,
             'children': [x.id for x in b.boxes] + [group(c) for c in b.children]}
        if np.abs(b.rot).max() > 1e-6: g['rotation'] = vec(b.rot)
        return g

    texs = []
    for i, (name, png) in enumerate(textures):
        texs.append({
            'path': '', 'name': name, 'folder': 'entity', 'namespace': '', 'id': str(i), 'group': '',
            'width': model.tex, 'height': model.tex, 'uv_width': model.tex, 'uv_height': model.tex,
            'particle': False, 'use_as_default': i == 0, 'layers_enabled': False, 'sync_to_project': '',
            'render_mode': 'default' if i == 0 else 'emissive', 'render_sides': 'double', 'frame_time': 1,
            'frame_order_type': 'loop', 'frame_order': '', 'frame_interpolate': False, 'visible': True,
            'internal': True, 'saved': False, 'uuid': uid('tex', name),
            'source': 'data:image/png;base64,' + base64.b64encode(png).decode()})

    an = []
    for a in anims:
        animators = {}
        for bone, chans in a['bones'].items():
            kfs = []
            for ch in ('rotation', 'position', 'scale'):
                for t, v in chans.get(ch, ()):
                    kfs.append({'channel': ch, 'data_points': [dict(zip('xyz', (str(r4(x)) for x in v)))],
                                'uuid': uid('kf', a['id'], bone, ch, tkey(t)), 'time': r4(t), 'color': -1,
                                'interpolation': 'catmullrom'})
            animators[uid('bone', bone)] = {'name': bone, 'type': 'bone', 'keyframes': kfs}
        if a.get('timeline'):
            animators['effects'] = {'name': 'Effects', 'type': 'effect', 'keyframes': [
                {'channel': 'timeline', 'data_points': [{'script': s}], 'uuid': uid('fx', a['id'], tkey(t)),
                 'time': r4(t), 'color': -1, 'interpolation': 'linear'} for t, s in a['timeline']]}
        an.append({'uuid': uid('anim', a['id']), 'name': a['id'],
                   'loop': {'loop': 'loop', 'hold': 'hold', 'once': 'once'}[a['loop']],
                   'override': False, 'length': r4(a['length']), 'snapping': a.get('snapping', 100),
                   'selected': False, 'anim_time_update': '', 'blend_weight': '', 'start_delay': '',
                   'loop_delay': '', 'animators': animators})

    return {
        'meta': {'format_version': '4.10', 'model_format': 'geckolib_model', 'box_uv': False},
        'name': ID, 'model_identifier': ID, 'geckolib_model_type': 'Entity',
        'visible_box': [visible[0], visible[1], visible[2]],
        'variable_placeholders': '', 'variable_placeholder_buttons': [], 'timeline_setups': [],
        'unhandled_root_fields': {},
        'resolution': {'width': model.tex, 'height': model.tex},
        'elements': elements, 'outliner': [group(b) for b in model.bones if b.parent is None],
        'textures': texs, 'animations': an}


def write_json(obj, path):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, separators=(',', ':'), ensure_ascii=False)
