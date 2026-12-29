"""Build the generic head asset offline. See portrait-fit/assets/ORIGIN.md.

Uses only the CC0 'body' mesh to extract the head. All measurements, data
selection, deformations and the capped neck below are authored here.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "portrait-fit" / "scripts"))
from portrait_fit.head import HEAD_ID, HEAD_PATH, fingerprint  # noqa: E402

SOURCE_SHA = "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c"
ORIGIN = [0, 7.28, .65]


def mesh(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Unrecognized MakeHuman base.obj, cannot reuse vertex bindings")
    lines = raw.decode("utf8").splitlines()
    v = np.array([line.split()[1:4] for line in lines if line.startswith("v ")], dtype=float)
    body = lines[lines.index("g body") + 1:lines.index("g helper-tights")]
    f = np.array([[int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                  for line in body if line.startswith("f ")])
    f = f[v[f, 1].min(axis=1) > 5.82]
    source_ids, inv = np.unique(f.flatten(), return_inverse=True)
    f = inv.reshape(-1, 4)
    vertices = (v[source_ids] - ORIGIN) * 10.
    # Order the free boundary by reversed directed edges before finishing the neck.
    edges = {(a, b) for face in f for a, b in zip(face, np.roll(face, -1))}
    seam = {b: a for a, b in edges if (b, a) not in edges}
    ring = [min(seam)]
    while seam[ring[-1]] != ring[0] and len(ring) <= len(seam):
        ring.append(seam[ring[-1]])
    if len(ring) != len(seam) or len(ring) != 48:
        raise ValueError("Expected a single 48-vertex ring")
    step = 2 * np.pi / len(ring)
    # rear at index 12 and front at index 36, following the CC0 source seam
    angles = (np.arange(len(ring)) - 12) * step
    boundary = np.column_stack([5.75 * np.sin(angles), np.full(len(ring), -15.1),
                                -4.5 - 5.05 * np.cos(angles)])
    # Progressively level the irregular source boundary without collapsing edges.
    vertices[ring] = vertices[ring] * .54 + boundary * .46
    quads = list(f)
    for y, radius in [(-15.8, 1.), (-16.05, .991), (-16.15, .946), (-16.15, .73),
                      (-16.15, .34)]:
        row = (boundary - [0, -15.1, -4.5]) * radius + [0, y, -4.5]
        new = np.arange(len(vertices), len(vertices) + len(row))
        vertices = np.vstack([vertices, row])
        quads.extend(np.column_stack([ring, np.roll(ring, -1), np.roll(new, -1), new]))
        ring = new
    for i in range(0, len(ring), 2):
        quads.append([ring[i], ring[i + 1], ring[(i + 2) % len(ring)], len(vertices)])
    vertices = np.vstack([vertices, [0, -16.15, -4.5]])
    return vertices, np.asarray(quads, dtype=np.int32), dict(zip(source_ids.tolist(), range(len(source_ids))))


def bindings(V, F, source_to_head):
    """Hand-labelled feature correspondences. Values are MP ids -> CC0 vertex,
    or (MP image-left, MP image-right, CC0 vertex on image-left). Some
    attachments interpolate on surface edges. Jaw outline anchors are proxies.
    """
    triangles = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    by_first = {}
    for t in triangles:
        for i, vertex in enumerate(t):
            by_first.setdefault(vertex, np.roll(t, -i))
    records = {}

    def add(role, weight, *items):
        for item in items:
            index = source_to_head[item[-1]]
            pairs = [(item[0], index)]
            if len(item) == 3:
                distance = np.linalg.norm(V - V[index] * [-1, 1, 1], axis=1)
                if V[index, 0] >= 0 or min(distance) > .002:
                    raise ValueError((item, V[index], min(distance)))
                pairs.append((item[1], int(distance.argmin())))
            for mp_id, vertex in pairs:
                if mp_id in records:
                    raise ValueError("Repeated semantic id")
                records[mp_id] = (by_first[vertex], role, weight)
    add("corner", 1., (33, 263, 21), (133, 362, 67))
    add("lid", .54, (159, 386, 1), (145, 374, 44), (160, 387, 0), (158, 385, 54),
        (144, 373, 41), (153, 380, 47), (157, 384, 57), (154, 381, 50),
        (161, 388, 9), (163, 390, 33))
    add("bridge", .91, (168, 136), (6, 133), (197, 131), (195, 164), (5, 291))
    add("nose", 1., (4, 5054), (1, 297), (2, 317), (94, 307), (98, 327, 320),
        (97, 326, 313), (64, 294, 319), (129, 358, 337))
    add("nose", .67, (48, 278, 336), (49, 279, 339), (60, 290, 328))
    add("lip", .66, (0, 455), (13, 474), (14, 493), (17, 492), (61, 291, 441),
        (40, 270, 447), (37, 267, 457), (39, 269, 5351), (84, 314, 486),
        (78, 308, 438))
    add("brow", .34, (70, 300, 3743), (63, 293, 232), (105, 334, 231),
        (66, 296, 230), (107, 336, 233), (46, 276, 212), (53, 283, 207),
        (52, 282, 206), (65, 295, 205), (55, 285, 209))
    add("forehead", .18, (10, 251), (151, 5320), (9, 234), (8, 220))
    add("chin", .79, (152, 5296), (175, 5171), (199, 5162), (200, 733))
    add("cheek", .35, (50, 280, 5133), (101, 330, 5060), (116, 345, 902),
        (205, 425, 5150), (118, 347, 908), (123, 352, 5177), (187, 411, 5151),
        (36, 266, 5147))
    add("outline", .48, (127, 356, 5754), (234, 454, 5433), (93, 323, 5673),
        (132, 361, 932), (58, 288, 739), (172, 397, 740), (136, 365, 742),
        (150, 379, 743), (149, 378, 920), (176, 400, 921), (148, 377, 727))
    # Eyelid topology and midline spacing vary substantially. Constrain
    # fractional positions along actual surface edges, never float in space.
    by_edge = {}
    for t in triangles:
        for k, a in enumerate(t):
            for b in (t[k-1],t[(k+1)%3]):
                by_edge.setdefault((int(a),int(b)), t)
    bary = {i: [1.,0.,0.] for i in records}
    def shift(ids, other, fraction):
        j = source_to_head[other]
        for mp in ids:
            tri, region, confidence = records[mp]
            a, b = tri[0], j
            if V[a,0] > .001:
                d = np.linalg.norm(V - V[j] * [-1,1,1], axis=1)
                if d.min() > .002:
                    raise ValueError("No symmetric vertex")
                b = int(d.argmin())
            triangle = by_edge[a,b]
            bary[mp] = [1.-fraction if v == a else fraction if v == b else 0. for v in triangle]
            records[mp] = triangle, region, confidence

    shift([159,386],0,.50)
    shift([160,387],6,.86)
    shift([144,373],36,.48)
    shift([163,390],36,.36)
    shift([153,380],50,.21)
    shift([154,381],5080,.82)
    shift([157,384],60,.55)
    shift([6],134,.69)
    shift([4],294,.58)
    shift([1],302,.56)
    shift([94],312,.37)
    shift([2],312,.74)
    shift([97,326],285,.45)
    shift([129,358],5056,.87)
    shift([64,294],323,.48)
    shift([199],5211,.43)
    shift([0],466,.42)
    shift([37,267],460,.59)
    shift([40,270],448,.84)
    shift([39,269],5352,.83)
    shift([61,291],442,.83)
    shift([78,308],443,.35)
    shift([17],496,.43)
    shift([84,314],480,.23)
    shift([66,296],229,.46)
    shift([65,295],204,.31)
    shift([52,282],204,.44)
    tri, roles, weights = zip(*records.values())
    return dict(ids=np.array(list(records), np.int32), tri=np.array(tri, np.int32),
                roles=np.asarray(roles), confidence=np.asarray(weights, np.float32),
                bary=np.array(list(bary.values()), np.float32))


def controls(vertices):
    # Centimetres in model space. Each coefficient has a soft unit prior.
    eyes = np.array([[-3.0775, .04, 5.9535], [3.0775, .04, 5.9535]])
    x, y, z = np.vstack([vertices, eyes]).T
    a, sign = np.abs(x), np.tanh(x / 1.15)

    def gaussian(cx, cy, cz, sx, sy, sz):
        return np.exp(-.5 * (((a - cx) / sx)**2 + ((y - cy) / sy)**2 + ((z - cz) / sz)**2))

    def smooth(t):
        s = np.clip(t, 0, 1)
        return s*s*(3-2*s)

    def vec(dx=0, dy=0, dz=0):
        return np.stack(np.broadcast_arrays(dx, dy, dz, x)[:3], axis=1)

    face = smooth((z+2.)/7.) * smooth((y+14.)/4.)
    jaw = gaussian(4.8, -7.3, 3.15, 3.7, 3.0, 5.4)
    chin = gaussian(0, -10.25, 7.9, 2.55, 1.8, 3.0)
    cheek = gaussian(5.45, -2.0, 5.2, 2.35, 2.05, 3.8)
    socket = gaussian(3.08, .02, 6.72, 1.87, 1.24, 2.65)
    lid = gaussian(3.08, .02, 7.42, 1.24, .61, 1.05)
    arch = gaussian(2.85, .41, 7.55, .73, .44, .73)*smooth((y+.16)/.55)*smooth((z-6.1)/.87)
    lid_edge = smooth((z-6.2)/.96)*lid
    orbit = smooth((a-.18)/1.85) * gaussian(3.08, 0, 6.66, 2.7, 1.9, 3.3)
    root = gaussian(0, -.44, 8.9, 1.24, 2.25, 2.0)
    nose = gaussian(0, -3.7, 9.6, 1.58, 1.41, 1.7)
    tip = gaussian(0, -3.8, 10.15, .96, .86, 1.05)
    alar = gaussian(1.24, -3.98, 8.92, .92, .93, 1.38)
    philtrum = gaussian(0, -6.0, 9., 1.85, 1.05, 1.55)
    mouth = gaussian(0, -6.85, 8.55, 2.8, 1.35, 2.45)
    lip = gaussian(0, -6.78, 9.03, 1.84, 1., 1.25)
    corner = gaussian(2.23, -6.82, 7.91, 1.34, 1.1, 1.85)
    lower = smooth((-.75-y)/8.7) * smooth((z+2)/6.7) * smooth((y+15.)/4.)
    brow = gaussian(3.25, 1.95, 7.92, 2.7, 1.05, 2.55)
    width = gaussian(4.5, -1.2, 2.8, 5.6, 7.0, 7.0)
    shapes = {
        "head_width": vec(.047*x*width),
        "temple_width": vec(.24*sign*gaussian(6.7, .8, 1.85, 2.25, 3.0, 4.25)),
        "forehead_slope": vec(dz=.35*gaussian(0, 6., 7.9, 4.68, 3., 2.9)),
        "cheek_width": vec(.355*sign*cheek),
        "cheek_depth": vec(dz=.31*cheek),
        "lower_face_height": vec(dy=-.63*lower),
        "jaw_width": vec(.47*sign*jaw),
        "jaw_angle": vec(dy=-.38*jaw),
        "chin_width": vec(.18*x*chin),
        "chin_height": vec(dy=-.34*chin),
        "chin_depth": vec(dz=.50*chin),
        "eye_spacing": vec(.24*sign*orbit),
        "eye_level": vec(dy=.255*orbit),
        "eye_depth": vec(dz=.29*socket),
        "eye_width": vec(.165*sign*(a-3.08)*socket),
        "eye_opening": vec(dy=.44*(y-.02)*lid_edge, dz=-.24*(y-.02)**2*lid_edge),
        "eye_tilt": vec(dy=.108*(a-3.08)*socket),
        "brow_ridge": vec(dz=.23*brow),
        "bridge_height": vec(dz=.31*root),
        "nose_width": vec(.144*x*(.85*alar+.23*nose)),
        "nose_length": vec(dy=-.31*(nose+.27*alar+.17*root)),
        "nose_depth": vec(dz=.34*nose+.09*tip),
        "nose_tip_angle": vec(dy=.22*tip, dz=.105*(y+3.8)*tip),
        "mouth_level": vec(dy=.265*mouth),
        "mouth_width": vec(.135*x*(.47*mouth+.66*corner)),
        "mouth_depth": vec(dz=.26*mouth),
        "upper_lip_depth": vec(dz=.123*philtrum),
        "lip_height": vec(dy=.31*(y+6.78)*lip),
        "midface_length": vec(dy=-.235*face*smooth((1.-y)/4.0)*smooth((y+10.)/5.0)),
        "upper_lid_arch": vec(dy=.174*arch, dz=-.041*arch),
        "alar_level": vec(dy=.235*gaussian(1.37, -3.93, 8.9, .79, .89, 1.05)),
        "lip_corner_curve": vec(dy=.22*gaussian(2.18, -6.82, 8.08, .94, 1.04, 1.73)),
    }
    # A compact per-photo nuisance model. No gaze or iris controls enter the fit.
    hinge = smooth((z-1.0)/6.8)*smooth((y+15.6)/4.0)
    mandible = smooth((-6.26-y)/1.35)
    seam = smooth((-6.706-y-.021*(a/2.1)**2)/.108)
    lip_area = smooth((3.0-a)/1.2)*smooth((z-6.6)/1.6)
    opened = hinge * ((1-lip_area)*mandible + lip_area*seam)
    expressions = {
        "jaw_open": vec(dy=-1.72*opened, dz=-.55*opened),
        "smile": vec(.32*sign*corner, .58*corner+.13*cheek, -.23*corner),
        "squint": vec(dy=-.78*(y-.01)*lid_edge+.065*cheek, dz=.31*(y-.01)**2*lid_edge),
        "brow_raise": vec(dy=.47*brow),
        "lip_purse": vec(-.16*x*mouth, 0, .265*lip),
    }
    fields = np.array(list(shapes.values()), np.float32)
    return dict(eyes=eyes.astype(np.float32), d_eyes=fields[:, -2:],
                dV=fields[:, :-2], dE=np.array(list(expressions.values()), np.float32)[:, :-2],
                shape_names=np.array(list(shapes)), expression_names=np.array(list(expressions)),
                eye_radius=np.array(1.577, np.float32))


def build(source, output):
    vertices, faces, table = mesh(source)
    data = dict(model_id=np.asarray(HEAD_ID), V=vertices.astype(np.float32), F=faces)
    data.update(bindings(vertices, faces, table))
    data.update(controls(vertices))
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **data, fingerprint=np.asarray(fingerprint(data)))
    print("Built", len(vertices), "verts", len(faces), "quads", len(data["ids"]), "anchors", fingerprint(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="MakeHuman community base.obj")
    parser.add_argument("--output", type=Path, default=HEAD_PATH)
    args = parser.parse_args()
    build(args.source, args.output)

