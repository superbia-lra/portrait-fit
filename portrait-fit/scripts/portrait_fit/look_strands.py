"""Seeded, editable 3D strands in model centimetres. No cards or image planes."""
import numpy as np

TAU = 2*np.pi


def smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3.-2.*t)


def interpolate(keys,t):
    points=np.asarray(keys,dtype=np.float32)
    a=np.clip(t,0.,1.)*(len(points)-1)
    i=np.minimum(a.astype(int),len(points)-2)
    f=(a-i)[...,None]
    p0,p1,p2,p3=points[np.maximum(i-1,0)],points[i],points[i+1],points[np.minimum(i+2,len(points)-1)]
    return p1+.5*f*((p2-p0)+f*((2*p0-5*p1+4*p2-p3)+f*(3*(p1-p2)+p3-p0)))


def unit(t):
    return t/np.maximum(np.linalg.norm(t,axis=-1,keepdims=True),1.e-7)


def packed(curves,radius):
    a=np.asarray(curves,dtype='f')
    r=np.broadcast_to(radius,a.shape[:2]).astype("f")
    if (a.ndim!=3 or a.shape[-1]!=3 or a.shape[1]<2 or
            not np.isfinite(a).all() or not np.isfinite(r).all() or not (r>0).all()):
        raise ValueError("无效的发丝曲线或半径")
    return a,r


def join(parts):
    return packed(np.concatenate([a for a,r in parts]),np.concatenate([r for a,r in parts]))


def brow_strands(guide, rng, density=1.):
    layers=[]
    for ribbon in np.asarray(guide).reshape(2,49,5,3):
        n=int(713*density)
        t=np.linspace(0,1,7,dtype="f")[None,:]
        u=rng.uniform(-.008,.90,(n,1)).clip(0,1)
        e=rng.uniform(-.93,.86,(n,1))
        thick=rng.uniform(.0024,.00470,(n,1))
        span=rng.uniform(.095,.192,(n,1))*(1.-.49*np.exp(-(u/.084)**2))
        a=np.minimum(1.,u+t*span)
        bands=interpolate(ribbon.reshape(49,-1),a).reshape(n,-1,5,3)
        lo,hi=bands[:,:,0],bands[:,:,-1]
        mid=bands[:,:,2]
        inner=np.exp(-np.square(u/.136))
        lift=.08+inner*1.13-.28*e+.46*np.sin(t*np.pi)+rng.normal(0,.23,(n,1))
        k=(e+t*lift).clip(-1.26,1.34)
        points=mid+(hi-lo)*.614*k[...,None]
        points[...,1]+=rng.normal(0,.067,(n,1))+.043*np.sin(np.pi*t)+.047*inner*t
        points[...,2]+=(.037+rng.uniform(0,.062,(n,1)))*np.sin(np.pi*t)-.035+.035*t
        layers.append(packed(points,thick*(1.-.90*t**1.48)))
    return join(layers)


def eyelash_strands(vertices,lids,rng,upper=True,accent=1.):
    strands=[]
    for up,low in lids:
        curve=vertices[up if upper else low]
        if abs(curve[0,0])<abs(curve[-1,0]):curve=curve[::-1]
        side=np.sign(curve[0,0])
        n=139 if upper else 63
        t=np.linspace(0.,1.,9)[None,:]
        pos=np.linspace(.026,.795,n)[:,None]+rng.normal(0,.005,(n,1))
        # The two inner control edges enter the tear duct; no lash grows there.
        root=interpolate(curve,pos)
        root[...,1]+=rng.normal(.060 if upper else -.042,.015,(n,1))
        root[...,2]+=.018
        span=(.65+.33*np.cos((pos-.26)*4.7))*rng.uniform(.62,1.18,(n,1))
        span*=((.885*accent) if upper else .36)
        dx=span*side*(.5-.63*pos+rng.normal(0,.092,(n,1)))
        dz=span*rng.uniform(.65,.92,(n,1))
        curl=span*rng.uniform(.73,1.08,(n,1))
        dy=(curl*(.93*t**1.92-.28*t) if upper else -curl*(.94*t-.05*t*t))
        delta=np.stack([dx*t,dy,dz*(1.13*t-.30*t*t)],axis=-1)
        thick=rng.uniform(.0047,.0088,(n,1))*(1. if upper else .63)
        strands.append(packed(root+delta,thick*(1.-.94*t**1.25)))
    return join(strands)


def stubble(vertices, faces, rng, density=1.):
    # Short hairs on outward-facing polygons of the mouth surround and chin.
    tri=np.vstack([faces[:,[0,1,2]],faces[:,[0,2,3]]])
    a,b,c=np.transpose(vertices[tri],(1,0,2))
    vec=np.cross(b-a,c-a)
    norm=unit(vec)
    x,y,z=((a+b+c)/3.).T
    u=abs(x)
    weight=(z>2.)*(norm[:,2]>-.15)*smooth((-y-4.0+1.3*(u>4.))/.94)
    weight*=smooth((u-1.0)*1.8)+.30
    # Spare the lip surface, nostrils and neck.
    weight*=smooth((np.square(x/2.92)+np.square((y+6.73)/1.31)-1.)*6.5)
    weight*=smooth((y+11.55)/.56)*smooth((6.45-u)/1.8)
    weight*=np.linalg.norm(vec,axis=1)
    if weight.sum()<=0:return None
    if density<=0:return None
    count=max(1,int(6250*density))
    i=rng.choice(len(tri),count,p=weight/weight.sum())
    bary=rng.dirichlet(np.ones(3),size=count)
    root=np.einsum('nk,nkj->nj',bary,vertices[tri[i]])
    length=rng.uniform(.044,.174,(count,1))
    t=np.linspace(0.,1.,4)
    d=unit(norm[i]+rng.normal(0,.42,(count,3))+[0.,-1.0,0.])
    v=root-.016*norm[i]
    p=v[:,None,:]+(length*d)[:,None,:]*t[None,:,None]
    p[:,:,1]-=.026*t[None,:]**2
    return packed(p,rng.uniform(.004,.008,(count,1))*(1.-.77*t))


# The scalp is represented in ellipsoidal coordinates. A sampled radius table
# follows the particular head, and length after the temple remains in centimetres.
ORIGIN=np.array([0.,1.,-.84],dtype='f')
AXES=np.array([7.56,11.1,9.58],dtype='f')


def roots(grid,direction,lift):
    a=np.mod(np.arctan2(direction[...,0],direction[...,2])/TAU,1.)*grid.shape[1]
    b=np.clip((np.arcsin(direction[...,1].clip(-1.,1.))/np.pi+.5)*(len(grid)-1),0.,len(grid)-1.01)
    i=np.floor(a).astype(int)%grid.shape[1]
    j=np.floor(b).astype(int)
    k=(i+1)%grid.shape[1]
    u=a-np.floor(a)
    v=b-j
    r0=grid[j,i]*(1.-u)+grid[j,k]*u
    r1=grid[j+1,i]*(1.-u)+grid[j+1,k]*u
    r=(r0*(1.-v)+r1*v)[...,None]
    d=direction*AXES
    return ORIGIN+d*r+unit(d)*lift[...,None]


def _cluster(rng,n,k,attrs):
    # Small groups of similar fibres, each with independent deviations.
    group=rng.integers(0,k,n)
    return {a:rng.random((k,1),dtype='f')[group] for a in attrs}


def flowing(grid,rng,part,style,density=1.,hair_y=6.):
    """Crown part, side locks, and a gravity-driven length beyond each temple."""
    n=int(23800*density)
    g=_cluster(rng,n,460,'spvalwhzcq')
    rnd=lambda sigma:rng.normal(0.,sigma,(n,1)).astype("f")
    t=np.linspace(0.,1.,36,dtype="f")[None,:]
    sign=np.where(g['s']<.5,-1.,1.).astype("f")
    # Allow a natural part to be visible rather than forcing two intersecting shells.
    wide=smooth(g['v']+rnd(.045))
    a0=.006+1.47*(g['a']**1.78)+rnd(.041)
    a0=np.clip(a0,-.014+rng.uniform(.000,.018,(n,1)),1.52)
    front=1.06-.36*smooth((a0-.27)/1.10)+rnd(.013)+.026*np.sin(a0*5.-.7)+.025*sign
    if style!='fringe':
        front-=np.clip((hair_y-5.7)*.145,-.073,.238)*(1.-smooth((a0-.20)/1.0))
    p0=(front+1.41)*np.clip(g['p']+rnd(.024),0.,1.)-1.41
    p0=np.minimum(p0,front)
    pf=np.clip(p0,0.,1.)
    side=smooth((a0-.5)/1.08)
    p1=p0-.43*pf**1.45+(.11*side+.032)*pf+(g['z']-.5)*.15+rnd(.028)
    if style=='bob':
        length=14.3+g['l']*2.5+rnd(.47)
    elif style=='fringe':
        length=22.+g['l']*10.+rnd(1.35)
    else:
        length=30.+g['l']*13.+rnd(1.8)
    length=np.maximum(length,10.)
    angle=np.pi*.5-a0
    arc=angle*10.2*np.maximum(.39,np.cos(.5*(p0+p1)))
    s=(arc+length)*t
    f=np.clip(s/np.maximum(arc,.08),0.,1.)
    liftf=1.-np.exp(-s/(1.75+wide))
    # A fuller crown and irregular flyaways; lateral spreading begins at the roots.
    stray=rng.random((n,1),dtype='f')
    frizz=(stray>.98).astype('f')
    offset=np.clip(1.-a0/1.43,0.,1.)
    volume=.30+.32*offset+1.68*wide+.45*frizz
    raise_h=volume*(.88+.33*np.sin(3.14*f))*liftf-.068*(1.-liftf)
    flow=f*.31+.69*smooth(f)
    p=p0+(p1-p0)*flow
    position=(part*.112+.067*np.sin(p*2.8)+.017*np.sin(p*9.9))*(1.-smooth(f))
    a=sign*(a0+angle*f)+position
    d=np.stack([np.cos(p)*np.sin(a),np.cos(p)*np.cos(a),np.sin(p)],axis=-1)
    pts=roots(grid,d,raise_h)
    w=TAU*g['w']
    fall=np.maximum(s-arc,0.)
    blend=smooth(fall/5.5)
    zextra=(g['c']-.50)*2.85
    amp=.24+.56*g['q']
    wave=amp*np.sin(.46*fall+w+.11*fall*g['p'])
    pts[...,1]-=fall
    pts[...,0]+=sign*blend*(.18+wave+.67*smooth((fall-8.)/14.))
    pts[...,2]+=blend*(zextra+.50*np.cos(.47*fall+w)+.47*wave)
    if style=='bob':
        tip=smooth((fall-length+5.)/5.)
        pts[...,0]+=sign*tip*(.53+1.09*g['z']+.34*np.sin(w+tip*4.2))
        pts[...,1]+=tip**2*(.67+1.54*g['z'])
        pts[...,2]+=tip*(1.05-2.35*g['q'])
    # Fine fibres vary in wave phase and amplitude without pointwise jagged noise.
    for i in range(3):
        pts[...,i]+=liftf*((.045+.09*stray+.27*frizz)*np.sin(s*(.76+.06*i)+g['h']*TAU+rnd(.43)+i*1.6)
                            +rnd(.04)*np.sin(1.83*s+w+i))
    radius=rng.uniform(.0045,.0098,(n,1))*(1.-.84*smooth((t-.69)/.31))*(1.-.35*frizz)
    return packed(pts,radius)


def _cap(rng,n,style,hair_y):
    g=_cluster(rng,n,max(450,n//36),'abcvwlkpt')
    jitter=lambda r:rng.normal(0,r,(n,1)).astype('f')
    g['a']=np.where(rng.random((n,1)) < (.83 if style=='coils' else .36),
                    rng.random((n,1),dtype='f'),g['a'])
    theta=(g['a']-.5)*TAU+jitter(.072)
    side=np.abs(theta)
    if style in ('parted','fringe','bob'):
        height=np.interp(side,[0,.3,.65,.91,1.25,1.5,1.85,2.32,np.pi],
                         [7.,6.72,5.92,4.51,1.2,.5,.2,-4.6,-5.6])
        if style!='fringe':
            height+=np.clip((hair_y-5.81)*.79,-.48,1.32)*(1.-smooth((side-.20)/.89))
    else:
        y0=hair_y
        rise=.43 if style=='swept' else .01
        height=np.interp(side,[0,.32,.64,.86,1.03,1.18,1.36,1.48,1.82,2.25,np.pi],
                        [y0-.12,y0+.16,y0+.20+rise,y0-.44+rise,y0-1.86,3.5,.1,1.54,1.3,-4.1,-5.3])
        # Break the hairline at two scales before adding individual root jitter.
        height+=np.exp(-side**2)*(.126*np.sin(13.*theta+.6)+.083*np.sin(24.*theta-1.))
    # Draw short roots across a continuous hairline with a feathered edge.
    boundary=(height-ORIGIN[1])/AXES[1]
    v=np.clip(g['b']+jitter(.065),0.,1.)
    if style=='coils':
        v=rng.random((n,1),dtype='f')**1.14
    y=boundary+(1.-boundary)*v+jitter(.016 if style=='swept' else .012)
    phi=np.arcsin(np.clip(y,-.75,.9999))
    polar=np.cos(phi)
    normals=np.stack([polar*np.sin(theta),np.sin(phi),polar*np.cos(theta)],axis=-1)
    return g,normals.astype('f'),jitter


def cropped(grid,rng,style,hair_y,density=1.):
    long_style=style in ('parted','fringe','bob')
    coils=style=='coils'
    n=int((10500 if long_style else (78000 if coils else 32200))*density)
    g,n0,jitter=_cap(rng,n,style,hair_y)
    t=np.linspace(0.,1.,10 if coils or long_style else 17,dtype="f")[None,:]
    x,y,z=[n0[...,j] for j in range(3)]
    crown=smooth((y-.24)/.53)*smooth((z+.65)/.83)
    front=smooth((z-.15)/.6)*smooth((y-.25)/.36)
    swirl=g['v']*TAU
    if long_style:
        towards=np.sign(x)*(.78+.30*np.sin(swirl))
    else:
        towards=(1.57 if hair_y<6.65 else .41)*crown+.35*np.sin(swirl)+.26*jitter(.34)
        if style=='swept':
            towards+=front*(1.21 if hair_y<6.65 else .86)*np.sin(swirl*.4+.34)
    vec=np.stack([towards,.0*x-.85+1.62*crown+.64*front,-.60-.40*crown+.32*np.cos(swirl)],axis=-1)
    if style=='swept':
        # Loose short roots on an exposed forehead still follow the upward flow.
        vec[...,1]+=smooth((z-.53)/.28)*smooth((y-.21)/.17)*.96
    tan=unit(vec-n0*np.sum(n0*vec,axis=-1,keepdims=True))
    across=unit(np.cross(n0,tan))
    if coils:
        length=.47+g['l']*.42+.24*crown
        curl=.102+.105*g['w']
        phase=g['p']*TAU+t*TAU*(1.05+g['k']*.8)
        d=unit(n0+tan*(t*length*.101)[...,None])
        h=-.059+length*t*.88
        pts=roots(grid,d,h)
        pts+=(t**.55*curl)[...,None]*(np.sin(phase)[...,None]*tan+np.cos(phase)[...,None]*across)
        r=rng.uniform(.0065,.0125,(n,1))*(1.-.74*t**2)
        return packed(pts,r)
    if long_style:
        length=3.25+g['l']*1.74
        volume=.23+.42*g['c']
    elif style=='crop':
        length=.95+g['l']*1.85+1.5*crown
        volume=.28+.40*g['c']+.35*crown
    else:
        length=2.1+g['l']*1.78+crown*(5.6+3.45*g['t'])
        volume=.31+.42*g['c']+crown*(.66+g['w']*1.12)+.68*front
    arc=length*t/9.75
    d=n0*np.cos(arc)[...,None]+tan*np.sin(arc)[...,None]
    dist=length*t
    rise=(1.-np.exp(-dist/.93))
    clump=(.068+.056*g['t']+.31*crown)*np.sin(dist*1.48+swirl)
    if style=='swept':
        clump+=front*(.28+.11*g['w'])*np.cos(dist*2.08+swirl)
    d=unit(d+across*(rise*(clump+jitter(.042))*.101)[...,None])
    lift=-.068+volume*rise*(1.-.43*t**3)+rise*(clump*.63+jitter(.11))
    pts=roots(grid,d,lift)
    r=rng.uniform(.005,.0107,(n,1))*(1.-.89*t**2)
    return packed(pts,r)


def groom(grid,profile,*,density=1.,seed=48217):
    rng=np.random.default_rng(seed)
    style=profile['style']
    if style=='none':return
    if style=='tucked':
        yield 'Scalp · 后梳发根',cropped(grid,rng,"crop",profile["hair_y"],density)
        yield 'Sweep · 耳后至颈侧',tucked(grid,rng,profile,density)
        return
    long_style=style in ('parted','fringe','bob')
    yield 'Scalp · 发根与短发',cropped(grid,rng,style,profile['hair_y'],density)
    if style=='swept':
        yield 'Forelock · 额发',forelock(grid,rng,profile,density)
    if long_style:
        pts,radii=flowing(grid,rng,profile['part'],style,density,profile['hair_y'])
        yield 'Lengths · 分缝与发束',packed(envelope(pts,profile),radii)
        yield 'Fringe · 额侧发束',face_locks(grid,rng,profile,density)


def _sides(p,sign,key,default):
    edges=p.get('edges',{})
    def pick(side):
        v=edges.get(side,[None]*11)[key[0]]
        return v[key[1]] if v is not None else default
    return np.where(sign<0,pick('left'),pick('right')).astype('f')


def envelope(pts,p):
    """The lower hair lengths can spread past the ears without moving any root."""
    x,y,z=np.moveaxis(pts,-1,0)
    sign=np.sign(np.mean(x[:,8:13],axis=1,keepdims=True))
    outer=np.clip(_sides(p,sign,(1,1),11.),8.5,16.1)
    widest=np.clip(_sides(p,sign,(3,1),10.8),8.6,14.)
    roll=smooth((-y+2.)/16.)
    spread=np.clip(.78*(widest-10.)+roll*(outer-widest),-.85,4.55)
    latent=np.clip((abs(x)-4.)/6.,0.,1.)
    strength=smooth((7.4-y)/11.)*latent
    x+=sign*spread*strength
    z+=.54*strength*roll
    if p['style']=='bob':
        short=smooth((-y-1.)/14.)
        x+=sign*short**2*(.54*np.cos(.43*z)-.37)
        y+=2.16*short
        z-=2.3*smooth((-y+2.)/6.)
    if p['style']=='fringe':
        z-=2.25*smooth((-y+3.)/5.)
    return pts


def face_locks(grid,rng,p,density):
    """Front locks lift from the scalp, then arc toward the temples or a short fringe."""
    fringe=p['style']=='fringe'
    bob=p['style']=='bob'
    n=int((3650 if fringe else 3890)*density)
    g=_cluster(rng,n,216,'aspwteml')
    normal=lambda r:rng.normal(0.,r,(n,1)).astype('f')
    sign=np.where(g['s']>.5,1.,-1.).astype('f')
    u=np.clip(g['a']+normal(.054),0.,1.)
    if fringe:u=np.minimum(1.,.065+u**.80)
    depth=(g['p']-.5)+normal(.069)
    w=(g['w']-.5)*2.
    part=p['part']
    width=25
    t=np.linspace(0.,1.,width,dtype='f')[None,:]
    edge=np.clip(_sides(p,sign,(6,0),5.3),1.15,6.4)
    coverage=np.clip((5.5-edge)/4.4,0.,1.)
    a0=part*.128+sign*(.016+u*.199+normal(.016))
    p0=.48+.50*g['t']+normal(.045)
    if fringe:
        end=1.415+.106*g['e']+.045*w-.069*u+.034*np.sin(u*8.)+normal(.025)
        reach=.119+.935*u**.84+.065*w
        # Low, broken fringes can turn over the brow and return towards the part.
        inner=smooth((1.75-edge)/1.68)*smooth((.33-u)/.25)
        end+=.064+.042*inner-.046*smooth((u-.57)/.33)
        reach+=.055*inner
        dr=(.95+.12*depth)*(.18*t+.30*smooth(t)+.49*t**2.75)
        arc=a0*(1.-.6*t)+sign*(reach*dr-.035*np.sin(t*np.pi)-.061*np.sin(2.25*np.pi*t))
        arc+=normal(.014)*t
        arc+=sign*(inner*(.104*np.sin(t*np.pi)-.172*t**8)+.082*u*t**7)
        polar_curl=.071*smooth((u-.37)/.51)*t**8
    else:
        end=1.49+.083*g['e']
        reach=.87+.43*u-.16*coverage+.025*w
        cut=(1.-u)*coverage
        # Density near the part comes from the same scalp coordinates as the longer locks.
        dr=(.24*t+.57*smooth(t)+.19*t*t)
        arc=a0*(1.-.77*t)+sign*(reach*dr-.41*cut*np.sin(np.pi*t**2.4))
        arc+=normal(.019)*t
    polar=p0+(end-p0)*t
    if fringe:
        polar-=polar_curl
    if not fringe:
        offset=np.clip((p['hair_y']-5.7)*.143,-.047,.218)
        polar-=offset*(1.-.42*coverage)*(1.-smooth((t-.29)/.59))
    direction=np.stack([np.sin(arc),np.cos(arc)*np.cos(polar),np.cos(arc)*np.sin(polar)],axis=-1)
    lift=-.06+(1.-np.exp(-t*5.5))*(1.10+depth*1.03+.24*np.sin(t*np.pi)+normal(.038))
    if fringe:lift+=t*(.12-.35*u)
    else:lift+=t*(.47+.50*u)
    pts=roots(grid,direction,lift)
    if not fringe:
        # Continue the final scalp tangent into separate locks below the ears.
        tip=pts[:,-1]
        tangent=(tip-pts[:,-3])*.70
        delta=(1.32 if bob else 4.45)
        offset=tip[:,None,:]
        a=np.linspace(0.,1.,14)[None,:]
        tangent[:,0]=np.clip(tangent[:,0],-.33,.33)
        tangent[:,2]=np.clip(tangent[:,2],-.8,.8)
        start=tangent[:,None,:]*(1.-np.exp(-7.*a[...,None]))*.89
        fall=(12.4+.98*w if bob else 22.+4.*w)
        x=sign*(.29*np.sin(9.*a+w)+a*.43+smooth((a-.67)/.33)*delta*(.64+depth))
        y=-fall*a
        z=a*.56*np.sin(5.*a+depth)+a*((-2.18 if bob else 1.1)+w*2.17)
        extra=offset+start+np.stack((x,y,z),axis=-1)
        pts=np.concatenate([pts,extra[:,1:,:]],axis=1)
    t=np.linspace(0.,1.,pts.shape[1])[None,:]
    for i in range(3):
        pts[:,:,i]+=smooth(t*5.)*(normal(.047)+(.032+g['m']*.042)*np.sin(t*16.+w*2.+i*1.7+normal(.64)))
    radius=rng.uniform(.0038,.0074,(n,1))*(1.-.94*smooth((t-.59)/.41))
    return packed(pts,radius)


def forelock(grid,rng,p,density):
    """A front wave following the individual height of the exposed forehead."""
    n=int(3780*density)
    g=_cluster(rng,n,115,'ashmlwd')
    jitter=lambda r:rng.normal(0,r,(n,1)).astype("f")
    t=np.linspace(0.,1.,29,dtype="f")[None,:]
    sweep=float(smooth((7.85-p["hair_y"])/2.15))
    u=(g['a']-.5)*2.+jitter(.073)
    a0=.672*u-.16*sweep+jitter(.097)
    hairline=p['hair_y']+.84*u*u+.97*g['h']+jitter(.23)+.48*sweep
    p0=np.arccos(np.clip((hairline-ORIGIN[1])/AXES[1],.27,.92))
    roll=g['s']-.5
    path=t*(1.19+roll*.26+.16*sweep)
    turn=(1.-np.exp(-4.8*t))
    across=sweep*(1.43-.57*u)+(1.-sweep)*(.63+1.25*roll)
    angle=a0+across*(.29*t+.58*turn*t+.20*np.sin(np.pi*t))
    phase=.050*g['m']+jitter(.022)
    lift=-.064+(.85+.73*g['d']+1.23*np.sin(np.pi*t**.74))*turn
    lift+=(.11+.32*(1.-sweep))*(np.sin(19.*t+roll*3.1)+jitter(.29))*turn
    polar=p0+phase+.091*np.sin(4.*t)*(1.-sweep)-path*(.76-.42*sweep)
    # Tilt the swept locks toward the viewer at the roots, then back over the crown.
    polar+=.032*turn+(.063*sweep)*np.sin(t*6.28)+turn*.092*np.sin(11.*t+roll*4.5)
    direction=np.stack((np.sin(angle)*np.sin(polar),
                        np.cos(polar),np.cos(angle)*np.sin(polar)),axis=-1)
    points=roots(grid,direction,lift)
    for i in range(3):
        points[:,:,i]+=turn*(jitter(.081)+.065*np.sin(t*18.+6.*g['w']+jitter(.79)+i))
    radius=rng.uniform(.0041,.0081,(n,1))*(1.-.93*smooth((t-.59)/.41))
    return packed(points,radius)


def tucked(grid,rng,p,density):
    """Mid-length hair swept from an exposed forehead past the back of the ears."""
    n=int(26300*density)
    g=_cluster(rng,n,680,'pswvcazfe')
    jitter=lambda r:rng.normal(0.,r,(n,1)).astype('f')
    u=np.clip(g["a"]+jitter(.027),0.,1.)
    sign=np.where(g['s']>.5,1.,-1.).astype('f')
    start=(sign*(.025+1.35*u**1.39)+jitter(.025)+.103*p['part'])
    front=np.clip((p["hair_y"]-1.)/11.1,.36,.78)
    front+=.058*np.sin(u*5.2)-.037*np.exp(-np.square((u-.045)/.088))-.43*smooth((u-.66)*3.)
    height=np.arcsin(front)+jitter(.042)
    first=np.arctan2(np.cos(height)*np.cos(start),np.sin(height))
    a0=np.arcsin(np.cos(height)*np.sin(start))
    polar0=first-(first+1.06)*np.clip(g['p']**1.51+jitter(.038),.0,1.)
    phase=TAU*g['c']
    edge=1.-smooth((g['p']-.02)*4.)
    a1=sign*(.28+1.08*smooth(g['w']*.92+u*.26)+jitter(.03))
    a1=a1*(1.-edge*.69)+sign*(1.31+jitter(.045))*edge*.69
    # Most locks pass behind the ear. Preserve some loose framing strands.
    polar1=-1.56-.05*g['f']+.36*edge*g['v']
    length=11.28+g['e']*4.28+jitter(.83)
    t=np.linspace(0.,1.,41,dtype='f')[None,:]
    reach=np.maximum(5.,(polar0-polar1)*8.51+np.abs(a1-a0)*2.)
    progress=(reach+length)*t
    f=np.clip(progress/reach,0.,1.)
    step=.26*f+.74*smooth(f)
    angle=a0+(a1-a0)*step+sign*(.095*np.sin(5.*f+phase)*f)
    polar=polar0+(polar1-polar0)*(.6*f+.4*step)
    direction=np.stack((np.sin(angle),np.cos(angle)*np.cos(polar),np.cos(angle)*np.sin(polar)),axis=-1)
    fly=g['z']>.96
    startlift=(1.-np.exp(-progress/(1.51+.43*g['c'])))
    vol=(.57+1.20*g['v']+.34*fly)*startlift
    volume=-.063+vol*(.87+.31*np.sin(f*np.pi)+.13*np.cos(f*9+phase))
    points=roots(grid,direction,volume)
    fall=np.maximum(progress-reach,0.)
    z=points[:,:,2]
    x=points[:,:,0]
    k=smooth(fall/5.5)
    tips=smooth((fall-length+4.4)/4.4)
    x+=sign*k*(.58*np.sin(.76*fall+phase)+.50*np.sin(4.3*f+g['w']*4.6))
    flare=np.clip((_sides(p,sign,(2,1),9.)-8.5)*.40,0.,1.3)
    x+=sign*tips*(.23+flare+(.38+2.15*g['z'])*np.cos(g['v']*2.63))
    points[:,:,1]+=tips**2*flare*(.44+1.54*g['z'])
    points[:,:,1]-=fall
    z+=k*(.81*np.sin(.4*fall+phase)+1.93*g['f']+.37*edge)+tips*(1.7*g["z"]-.73)
    for i in range(3):
        points[:,:,i]+=startlift*((.05+.19*fly)*np.sin(1.21*progress+phase+jitter(.61)+i)+jitter(.057))
    radius=rng.uniform(.004,.0082,(n,1))*(1.-.91*smooth((t-.68)/.32))*(1.-.27*fly)
    return packed(points,radius)
