"""A small static 3-D renderer for local camera comparisons.

Inputs are only vertices, a calibrated camera and the chart frame. The render
does not use image pixels. It uses a subdivided cage with Phong normals
so it is a diagnostic projection, not a substitute for the Blender beauty view.
"""
import cv2
import numpy as np

from .camera import project


def in_crop(xy, crop, size):
    return (np.asarray(xy) + .5 - np.asarray(crop[:2])) * (size/crop[2]) - .5


def crop_camera(K, crop, size):
    mat = np.asarray(K, float).copy()
    mat[:2,2] = in_crop(mat[:2,2], crop, size)
    mat[:2,:2] *= size / crop[2]
    return mat


def _normalize(v):
    return v/np.maximum(1e-9, np.linalg.norm(v,axis=-1,keepdims=True))


def _eyes(centers, radius):
    """Spherical eyes in head.eye_centers order."""
    lat, lon = 26, 48
    a,b = np.meshgrid(np.linspace(-np.pi/2,np.pi/2,lat+1),np.arange(lon)*2*np.pi/lon,indexing="ij")
    sphere = np.stack([np.cos(a)*np.sin(b),np.sin(a),np.cos(a)*np.cos(b)],axis=-1).reshape(-1,3)
    grid = np.arange((lat+1)*lon).reshape(-1,lon)
    u, v = grid[:-1].ravel(), np.roll(grid[:-1],-1,axis=1).ravel()
    tris = np.concatenate([np.stack([u,v,v+lon],axis=1),np.stack([u,v+lon,u+lon],axis=1)])
    return (np.concatenate([sphere*radius+c for c in centers]), np.tile(sphere,(2,1)),
            np.concatenate([tris,tris+len(sphere)]))


def subdivide(v, f):
    """One Catmull-Clark preview step on a closed manifold of quads."""
    n = len(v)
    centers = v[f].mean(axis=1)
    a, b = f.ravel(), np.roll(f,-1,axis=1).ravel()
    code = np.minimum(a,b).astype(np.int64)*n+np.maximum(a,b)
    order = np.argsort(code)
    i, j = order[::2], order[1::2]
    if not np.array_equal(code[i], code[j]):
        raise ValueError("Open edges cannot be smoothed using the closed-head stencil")
    edge_points = (v[a[i]]+v[b[i]]+centers[i//4]+centers[j//4])*.25
    edge = np.zeros(len(a),np.int32)
    edge[i] = edge[j] = np.arange(len(i))+n
    edges = edge.reshape(f.shape)
    c = n+len(i)+np.arange(len(f))
    quads = np.stack([a, edge, np.repeat(c,4), np.roll(edges,1,axis=1).ravel()],axis=1)
    degree = np.bincount(a)[:,None]
    total = np.zeros_like(v)
    np.add.at(total, a, np.repeat(centers,4,axis=0)+v[a]+v[b])
    smooth = (total/degree+(degree-3)*v)/degree
    return np.vstack([smooth,edge_points,centers]), quads


def _geometry(h, beta, expression):
    v, f = subdivide(h.deform(beta, expression), h.F)
    tri = np.concatenate([f[:,[0,1,2]], f[:,[0,2,3]]])
    # Area-weighted quad normals avoid a diagonal bias in facial highlights.
    nf = np.cross(v[f[:,2]]-v[f[:,0]],v[f[:,3]]-v[f[:,1]])
    ns = np.zeros_like(v)
    for j in range(4):
        np.add.at(ns, f[:,j], nf)
    eyeballs, ne, fe = _eyes(h.eye_centers(beta),h.eye_radius)
    # 0 skin, 1 subject's right eye, 2 brows, 3 subject's left eye.
    eye_ids = np.repeat(np.array([1, 3], np.uint8), len(eyeballs)//2)
    return (np.vstack([v,eyeballs]), np.vstack([_normalize(ns),ne]),
            np.vstack([tri,fe+len(v)]), np.r_[np.zeros(len(v),np.uint8),eye_ids])


def rasterize(screen, faces, normals, materials, size, *, tone=None):
    """Rasterize pixel centers with perspective-correct depth and normal interpolation."""
    p = screen[faces,:2]
    edge1, edge2 = p[:,1]-p[:,0], p[:,2]-p[:,0]
    area = edge1[:,0]*edge2[:,1]-edge1[:,1]*edge2[:,0]
    lo = np.ceil(np.clip(p.min(axis=1), 0, size)).astype(np.int32)
    hi = np.floor(np.clip(p.max(axis=1), -1, size-1)).astype(np.int32)
    w, h = (hi-lo+1).T
    valid = (area < -1e-8) & (w > 0) & (h > 0)
    indices = np.flatnonzero(valid)
    total = np.cumsum((w*h)[indices], dtype=np.int64)
    inv = np.zeros(size*size, dtype=np.float64)
    normal = np.zeros((size*size,3), dtype=np.float32)
    material = np.zeros(size*size,dtype=np.uint8)
    gray = np.ones(size*size,dtype=np.float32) if tone is not None else None
    start = 0
    while start < len(indices):
        begin = total[start-1] if start else 0
        stop = max(start+1, int(np.searchsorted(total, begin+130000,side="right")))
        block = indices[start:stop]
        start = stop
        lengths = w[block]*h[block]
        idx = np.repeat(block,lengths)
        local = np.arange(len(idx))-np.repeat(np.cumsum(lengths)-lengths, lengths)
        x = lo[idx,0]+local%w[idx]
        y = lo[idx,1]+local//w[idx]
        dx, dy = x-p[idx,0,0], y-p[idx,0,1]
        b = (dx*edge2[idx,1]-dy*edge2[idx,0])/area[idx]
        c = (dy*edge1[idx,0]-dx*edge1[idx,1])/area[idx]
        inside = (b >= -1.e-7) & (c >= -1.e-7) & (b+c <= 1.0000001)
        b, c = b[inside], c[inside]
        pixel = (y*size+x)[inside]
        f = faces[idx[inside]]
        weights = np.stack([1.-b-c,b,c],axis=1) / screen[f,2]
        reciprocal = weights.sum(axis=1)
        np.maximum.at(inv,pixel,reciprocal)
        keep = inv[pixel] == reciprocal
        pixel, f, weights = pixel[keep], f[keep], weights[keep]
        normal[pixel] = np.einsum("ijk,ij->ik",normals[f],weights)/reciprocal[keep,None]
        material[pixel] = materials[f[:,0]]
        if gray is not None:
            gray[pixel]=np.einsum("ij,ij->i",tone[f],weights)/reciprocal[keep]
    depth = np.divide(1., inv, out=np.zeros_like(inv), where=inv>0)
    planes=depth.reshape(size,size), _normalize(normal.reshape(size,size,3)), material.reshape(size,size)
    return (*planes,gray.reshape(size,size)) if gray is not None else planes


def _light(depth, normals, eye, R, gaze=None, gray=None):
    # Use only visible fragments for both performance and unambiguous alpha.
    y,x = np.nonzero(depth)
    n = normals[y,x].astype(np.float32)
    key = np.clip(n @ np.array([-.46,-.64,-.615],np.float32),0.,1.)
    fill = np.clip(n @ np.array([.88,-.19,-.41],np.float32),0.,1.)
    edge = np.clip(1+n[:,2],0,1)**3
    brightness = .422 + .46*key + .13*fill + .13*edge
    # Depth-based cavity term at three nearby scales, neutral with no baked photo.
    d = depth.astype(np.float32)
    mask = (d>0).astype(np.float32)
    occlusion = np.zeros_like(brightness)
    for size, strength, limit in ((.010,.16,.08),(.032,.15,.38),(.078,.12,1.2)):
        radius = max(3,round(len(d)*size)//2*2+1)
        average = cv2.blur(d,(radius,radius))[y,x]/np.maximum(.001,cv2.blur(mask,(radius,radius))[y,x])
        occlusion += np.clip((d[y,x]-average)/limit,0,1)*strength
    light = np.clip(brightness-occlusion, .19, 1.)
    rgb = light[:,None]*np.array([[231.,231.,227.]],np.float32)
    material = eye[y,x]
    if gray is not None:
        rgb *= gray[y,x,None]
    rgb[material == 2] *= .34
    iris = (material == 1) | (material == 3)
    if iris.any():
        local = n[iris] @ R
        if gaze is None:
            radius = np.linalg.norm(local[:,:2],axis=1)
            front = local[:,2] > 0
        else:
            # Rotate only the concentric pigment zones. The optical surface,
            # specular highlight and depth buffer stay fixed in this view.
            axis = gaze[material[iris]//2]
            radius = np.linalg.norm(np.cross(local, axis), axis=1)
            front = (local * axis).sum(axis=1) > 0
        color = np.where(radius<.144, .13, np.where(radius<.37,.36, np.where(radius<.397,.21,1.07)))
        color = np.where(front,color,1.)
        rgb[iris] *= color[:,None]
        glint = np.exp(-((local[:,0]+.112)**2+(local[:,1]-.16)**2)/.0024)
        rgb[iris] += (glint*113.)[:,None]
    result = np.zeros((*d.shape,4),np.uint8)
    result[y,x,:3] = np.clip(rgb[:,::-1],0,255).astype(np.uint8)
    result[y,x,3] = 255
    return result


def render(head, beta, view, crop, size=520, *, brows=None, gaze=None, tone=None):
    if not 32 <= size <= 1280 or not np.isfinite(crop).all() or crop[2] <= 0:
        raise ValueError("Invalid review frame")
    if gaze is not None:
        gaze = np.asarray(gaze, float)
        if (gaze.shape != (2, 3) or not np.isfinite(gaze).all()
                or not np.allclose(np.linalg.norm(gaze, axis=1), 1., rtol=0., atol=1.e-6)):
            raise ValueError("Expected two unit gaze axes in model space")
    verts, normals, faces, material = _geometry(head, beta, view["expression"])
    if brows is not None:
        v, f = brows["V"], brows["F"]
        ns = np.zeros_like(v)
        nf = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
        for j in range(3):
            np.add.at(ns, f[:,j], nf)
        faces = np.vstack([faces, f+len(verts)])
        verts = np.vstack([verts, v])
        normals = np.vstack([normals, _normalize(ns)])
        material = np.r_[material, np.full(len(v),2,np.uint8)]
    supersampled = min(1280, round(size*1.6))
    K = crop_camera(view["K"], crop, supersampled)
    R = np.asarray(view["R"],float)
    t = np.asarray(view["t"],float).ravel()
    screen = np.column_stack([project(verts,K,R,t), verts @ R[2] + t[2]])
    if tone is not None:
        tone=np.asarray(tone,float)
        if (tone.shape!=(len(head.V),) or not np.isfinite(tone).all()
                or tone.min()<.2 or tone.max()>1.):
            raise ValueError("Invalid study tone")
        skin,_=subdivide(tone[:,None],head.F)
        tone=np.r_[skin[:,0],np.ones(len(verts)-len(skin))]
    if brows is not None and "shade" in brows:
        colors=np.asarray(brows["shade"],float)
        if (colors.shape!=(len(brows["V"]),) or not np.isfinite(colors).all()
                or colors.min()<.20 or colors.max()>1.):
            raise ValueError("Invalid brow shading")
        if tone is None:
            tone=np.ones(len(verts))
        # Cancel the fixed fallback brow color in _light on these vertices.
        tone[-len(colors):]=colors/.34
    depth, light, group, *gray = rasterize(screen,faces,normals @ R.T,material,supersampled,tone=tone)
    image = _light(depth, light, group, R, gaze, *gray)
    image = cv2.resize(image,(size,size),interpolation=cv2.INTER_AREA)
    edge = (image[:,:,3] > 0) & (image[:,:,3] < 255)
    image[edge,:3] = np.clip(image[edge,:3].astype(float)*255/image[edge,3:4],0,255).astype(np.uint8)
    ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION,4])
    if not ok or not np.count_nonzero(depth):
        raise ValueError("Could not project the head into the review frame")
    return png.tobytes()

