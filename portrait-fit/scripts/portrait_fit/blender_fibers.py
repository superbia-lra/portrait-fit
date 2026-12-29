"""Independent hair collections, all positions in the head's own local space."""
import bpy
import numpy as np

from . import look_strands as strands, look_shader, blender_studio as studio


def collection(scene,name):
    group=bpy.data.collections.new(name)
    scene.collection.children.link(group)
    return group


def emit(group,name,values,material):
    points,radii=values
    n,l=points.shape[:2]
    data=bpy.data.hair_curves.new(name)
    data.add_curves([l]*n)
    data.attributes['position'].data.foreach_set('vector',np.ascontiguousarray(studio.xyz(points),dtype="f").ravel())
    thick=data.attributes.get("radius") or data.attributes.new("radius",'FLOAT','POINT')
    thick.data.foreach_set("value",np.ascontiguousarray(radii,dtype="f").ravel())
    data.set_types(type='CATMULL_ROM')
    data.materials.append(material)
    obj=bpy.data.objects.new(name,data)
    group.objects.link(obj)
    return obj


def scalp_hair(scene,grid,hair,*,density=1.):
    group=collection(scene,"05 · 头发 / Scalp")
    if hair['style']!='none':
        mat=look_shader.fiber('05 · 头发',hair['tint'],rough=.375 if hair['style']!='coils' else .5)
        salt=hair.get('salt',0.) if hair['style'] in ('crop','coils','swept') else 0.
        if salt:
            silver=look_shader.fiber('05 · 浅色发丝',(.57,.52,.46),rough=.46,coat=.085)
            rng=np.random.default_rng(28416)
        for name,values in strands.groom(grid,hair,density=density):
            if salt:
                p,r=values
                # Denser at the temples. These are inferred strands, not measured white roots.
                w=.48+.90*strands.smooth((np.abs(p[:,0,0])-3.68)/2.78)
                pale=rng.random(len(p))<w*salt
                if pale.any():emit(group,name+" · 浅色",(p[pale],r[pale]),silver)
                if pale.all():continue
                values=p[~pale],r[~pale]
            emit(group,name,values,mat)
    return group


def features(scene,positions,faces,params,guide,code,roots=None):
    rng=np.random.default_rng(891)
    h=params['hair']
    shade=np.array(h['tint'])
    brows=collection(scene,code+" · 眉毛")
    lashes=collection(scene,code+" · 上下睫毛")
    beard=collection(scene,code+" · 胡须")
    if guide is not None:
        contrast=(h.get('brow') or {}).get('density',.27)
        c=np.minimum(shade*.77+.008,[.22,.138,.094])*np.clip((.62-contrast)*2.7+.45,.43,1.49)
        emit(brows,code+' · Brows',strands.brow_strands(guide,rng,.62+contrast*.50),look_shader.fiber('03 · 眉毛',c,rough=.54,coat=.075))
    dark=np.minimum(shade*.4+.004,[.024,.013,.01])
    mat=look_shader.fiber('04 · 睫毛',dark,rough=.49,coat=.085)
    for upper,name in [(True,'Upper · 上睫毛'),(False,'Lower · 下睫毛')]:
        vals=strands.eyelash_strands(positions,params['lids'],rng,upper,h['lashes'])
        emit(lashes,code+' · '+name,vals,mat)
    if h['shave']>0.:
        vals=strands.stubble(positions,faces,rng,h['shave'])
        if vals is not None:
            emit(beard,code+' · Stubble',vals,look_shader.fiber('06 · 胡茬',shade*.86,rough=.59,coat=.055))
    if roots is not None:
        from .look_whiskers import grow
        profile=h['beard']
        for pale,values in grow(positions,roots,profile['style'],profile['grey']):
            color=(.73,.66,.61) if pale else profile['tint']
            label='银丝' if pale else '胡须'
            mat=look_shader.fiber('06 · '+label,color,rough=.511,coat=.074)
            emit(beard,code+' · '+label,values,mat)
    return [brows,lashes,beard]


def tooth_mesh(upper,lower,scale):
    """A generic upper enamel arch. Smooth chamfered tips remain distinct at portrait size."""
    gap=upper[1]-lower[1]
    depth=upper[2]-.665
    mid=.5*(upper[0]+lower[0])
    end=upper[1]-min(.958,.824*gap)
    widths=np.array([.864,.686,.74,.65,.61])*scale
    radius=3.5*scale
    verts,faces=[],[]
    # Width, wall thickness and edge roundover; local +Y points toward the gum.
    rings=[(0.,.64,.32),(.04,.80,.72),(.13,.956,.92),(.275,1.,1.),(.63,.99,1.13),(.94,.86,1.02),(1.,.66,.85)]
    segments=24
    for side in (-1,1):
        offset=.0035
        for j,w in enumerate(widths):
            start=len(verts)
            center=(offset+w*.5)
            offset+=w+.0009
            floor=end+(.043 if j==1 else .0)+.013*(j>1)+.012*center**2+.006*side
            length=(1.24,1.15,1.23,1.1,1.07)[j]
            for k,(dy,a,b) in enumerate(rings):
                for i in range(segments):
                    angle=i*np.pi*2/segments
                    u=np.sign(np.cos(angle))*abs(np.cos(angle))**.53
                    v=np.sign(np.sin(angle))*abs(np.sin(angle))**.66
                    theta=side*(center+u*a*w*.5)/radius
                    r=radius-.239+.234*b*v+.045*np.sin(np.pi*dy)
                    x=mid+np.sin(theta)*r
                    y=floor+dy*length+(.075*abs(u) if j==2 else .018*abs(u))*(1.-dy)
                    z=depth+np.cos(theta)*r-radius
                    verts.append((x,y,z))
                    if k:
                        i0=start+(k-1)*segments+i
                        i1=start+(k-1)*segments+(i+1)%segments
                        q=(i0,i0+segments,i1+segments,i1)
                        faces.append(q if side>0 else q[::-1])
            base=tuple(range(start,start+segments))
            cap=tuple(range(len(verts)-segments,len(verts)))
            faces.extend([base,cap[::-1]] if side>0 else [base[::-1],cap])
    return verts,faces


def teeth(scene,points,params,code):
    top,bottom=params['lips']
    upper,lower=points[top[len(top)//2]],points[bottom[len(bottom)//2]]
    width=np.linalg.norm(points[top[0]]-points[top[-1]])
    gap=upper[1]-lower[1]
    if gap<max(.25,.049*width) or width<2.5:return None
    group=collection(scene,code+" · 牙列占位 / Teeth")
    scale=float(np.clip(.98+(width-5.)*.056,.877,1.10))
    verts,faces=tooth_mesh(upper,lower,scale)
    mat,tree,bs=look_shader.material("07 · 牙釉质参考",(.77,.722,.617),.295,.39)
    bs.inputs['Subsurface Weight'].default_value=.20
    bs.inputs['Subsurface Scale'].default_value=.13
    bs.inputs['Coat Weight'].default_value=.135
    # Low diffuse bounce inside the dark catalogue oral cavity. Not a measured tooth colour.
    bs.inputs['Emission Color'].default_value=(.84,.78,.69,1.)
    bs.inputs['Emission Strength'].default_value=.226
    obj=studio.mesh(group,code+' · 参考上牙弓',studio.xyz(verts).tolist(),faces,mat)
    obj["说明"]="通用上牙弓，仅供观察口腔遮挡。没有从照片推断牙齿数目、形状或咬合。"
    mod=obj.modifiers.new("齿缘","SUBSURF")
    mod.render_levels=1
    return group


def collar(scene):
    """A clothed display plinth covers the cut edge of the generic short neck."""
    group=collection(scene,"06 · 可选高领 / Collar")
    mat,tree,bs=look_shader.material("08 · 深色针织展示领",(.033,.043,.062),.79,.28)
    bs.inputs['Sheen Weight'].default_value=.30
    bs.inputs['Sheen Roughness'].default_value=.67
    coord=look_shader.node(tree,'TexCoord',-510,80)
    noise=look_shader.node(tree,'TexNoise',-280,90)
    noise.inputs['Scale'].default_value=37.
    noise.inputs['Detail'].default_value=2.1
    bump=look_shader.node(tree,'Bump',70,10)
    bump.inputs['Strength'].default_value=.36
    bump.inputs['Distance'].default_value=.024
    tree.links.new(coord.outputs['Object'],noise.inputs[0])
    tree.links.new(noise.outputs['Fac'],bump.inputs['Height'])
    tree.links.new(bump.outputs[0],bs.inputs['Normal'])
    # local Y, horizontal radius, front/back radius, collar roll, ribbing
    rings=[(-13.71,4.05,3.86,.20,0.),(-13.15,4.42,4.38,.37,.012),
           (-13.,4.97,4.92,.39,.023),(-13.04,5.14,5.12,.39,.035),
           (-13.21,5.22,5.14,.38,.044),(-13.84,5.30,5.17,.39,.046),
           (-14.2,5.41,5.24,.39,.046),(-14.45,5.5,5.28,.39,.036),
           (-14.6,5.44,5.23,.34,.027),(-14.67,5.36,5.21,.32,.013),
           (-14.78,5.50,5.36,.30,.012),(-15.2,6.4,5.93,.25,.0),
           (-15.76,8.57,6.8,.2,.0),(-16.75,11.74,7.69,.12,0.),
           (-18.3,15.38,8.79,.05,0.),(-20.5,17.8,9.23,0.,0.),
           (-24.,19.,10.,0.,0.)]
    n=480
    verts,faces=[],[]
    for k,(y,rx,rz,dip,rib) in enumerate(rings):
        for i in range(n):
            angle=i*2*np.pi/n
            sin,cos=np.sin(angle),np.cos(angle)
            f=rib*np.sin(angle*96.)+.052*np.sin(angle*5.2+y*.81)*abs(sin)
            rear=max(0.,.16-cos)
            verts.append(((rx*1.10+f+.48*rear)*sin,y-dip*cos+.075*np.cos(3*angle-.2),
                          -4.26+(rz*1.135+f)*cos-1.11*rear))
            if k:
                u=k*n+i
                v=k*n+(i+1)%n
                faces.append((u-n,u,v,v-n))
    obj=studio.mesh(group,'Collar · 展示用高领',studio.xyz(verts).tolist(),faces,mat)
    obj["说明"]="用于遮住头颈截面。衣领与肩部不代表照片中的服装或身材。"
    sm=obj.modifiers.new("柔化织物","SUBSURF")
    sm.render_levels=1
    return group
