"""NumPy facial hair roots. A single set of rest-space coordinates supports every pose."""
import numpy as np
from .look_strands import packed,smooth,unit


def _bands(v,edges):
    values=[]
    for e in edges:
        sort=np.argsort(v[e,0])
        values.append((v[e,0][sort], v[e,1][sort]))
    return values


def _weights(p,n,parts,kind,confidence):
    x,y,z=p.T
    a=np.abs(x)
    top,bottom=parts
    u=np.interp(x,*top)
    l=np.interp(x,*bottom)
    # Work on the skin, excluding inner lip, nose, eyelids, ears and the open neck cut.
    skin=(z>.59)&(n[:,2]>-.31)&(a<7.23)&(y<.86)&(y>-11.85)
    upper=(smooth((y-u-.024)/.21)*smooth((-y-4.61-.43*(a/2.41)**2)/.34)
           *smooth((2.77-a)/.44)*(.90+.10*smooth(a/.29)))
    upper*=smooth((z-6.04)/1.04)
    # Corner tails curve round the mouth rather than bridging the moving lip opening.
    tail=smooth((a-2.06)/.23)*smooth((3.02-a)/.36)*smooth((-y-5.78)/.41)*smooth((y+8.59)/.84)
    tail*=smooth((z-4.)/2.3)
    tuft=smooth((l-y-.016)/.22)*smooth((1.27-a)/.43)*smooth((y+9.34)/.60)
    chin=smooth((l-y-.28)/1.07)*smooth((3.76-a)/1.26)*smooth((z-1.52)/2.33)
    line=-8.22+1.36*np.maximum(0.,a-2.06)
    cheeks=smooth((line-y+.33)/1.55)*smooth((a-2.38)/1.30)*smooth((7.05-a)/.51)
    jaw=smooth((a-1.18)/1.8)*smooth((-y-7.2+.46*(a-3.5))/.96)
    sideburn=smooth((a-5.6)/.86)*smooth((-y+.51)/1.06)*smooth((4.10-z)/1.94)*smooth((y+8.)/2.)
    rim=np.maximum.reduce([cheeks,.74*sideburn,.78*jaw])*smooth((z-.61)/.90)
    lower=np.maximum(tuft*.74,chin)
    if kind=="moustache":
        lower[:]=rim[:]=tail[:]=0.
    elif kind=="goatee":
        rim[:]=0.
        lower*=smooth((2.8-a)/.91)
    areas=np.stack((upper*3.06,tail*1.3,lower,rim*.77))
    weight=areas.max(axis=0)*skin*smooth((y+11.78)/.97)
    bound=np.where((upper>.05)|(sideburn>.2),.32,.061)
    weight*=bound+(1.-bound)*confidence**1.31
    return weight,areas.argmax(axis=0),u


def anchors(rest,faces,borders,confidence,style):
    """Accept roots by triangle area and observed occupation. Exclude lip surface at the root."""
    rng=np.random.default_rng(2417)
    tris=np.vstack((faces[:,[0,1,2]],faces[:,[0,2,3]]))
    a,b,c=rest[tris].transpose(1,0,2)
    norm=np.cross(b-a,c-a)
    area=np.linalg.norm(norm,axis=1)
    tile=(a+b+c)/3.
    width=_bands(rest,borders)
    norm=unit(norm)
    w,_,_=_weights(tile,norm,width,style,confidence[tris].mean(1))
    prob=area*w
    count={"moustache":2170,"goatee":6790,"short":20840,"full":25410}[style]
    if not (prob.sum()>0 and np.isfinite(prob).all()):
        raise ValueError("缺少可附着的胡须区域")
    candidate=rng.choice(len(tris),count*2,p=prob/prob.sum())
    ids=tris[candidate]
    bary=rng.dirichlet([1.]*3,len(ids))
    roots=np.einsum("ij,ijk->ik",bary,rest[ids])
    keep,parts,edge=_weights(roots,norm[candidate],width,style,(confidence[ids]*bary).sum(1))
    hit=np.flatnonzero(keep>.01)[:count]
    return ids[hit],bary[hit],parts[hit],(roots[:,1]-edge)[hit]


def grow(pos,roots,style,grey):
    rng=np.random.default_rng(49207)
    ids,bary,part,lip=roots
    a,b,c=pos[ids].transpose(1,0,2)
    normal=unit(np.cross(b-a,c-a))
    root=np.einsum("ij,ijk->ik",bary,pos[ids])
    x,y,z=root.T
    n=len(x)
    sign=np.sign(x)
    short=style=="short"
    # The hair immediately under the nose runs away from the philtrum and toward the corners.
    upper=part==0
    sides=part==3
    tail=part==1
    center=(part==2)&(y<-8.73)
    down=np.stack((sign*np.where(upper,.38,.054),-np.ones(n),np.where(sides,-.19,.078)),axis=1)
    eff=np.where(upper,.69,np.where(tail,.44,.49))
    axis=unit(down+normal*eff[:,None]+rng.normal(0,.17,(n,3)))
    axis[:,1]=np.minimum(axis[:,1],-.055)
    axis=unit(axis)
    bend=unit(np.cross(normal,axis))
    tip=unit(np.cross(axis,bend))
    length=np.where(upper,1.02,np.where(sides,1.04,.83))
    length+=center*.54+smooth((-y-8.)/2.)*.32
    length*=rng.uniform(.52,1.23,n)
    length*=.54 if short else 1.
    limit=np.maximum(lip-rng.uniform(.004,.12,n),.028)
    length=np.where(upper,np.minimum(length,limit/np.maximum(.2,-axis[:,1])),length)
    t=np.linspace(0.,1.,10)[None,:]
    step=t*length[:,None]
    phase=rng.uniform(0,2*np.pi,(n,1))
    arc=.23*np.sin(4.5*t)
    wave=.083*np.sin(phase+t*7.36)+.036*np.cos(15*t+phase)
    p=root[:,None,:]-.018*normal[:,None,:]+axis[:,None,:]*step[...,None]
    p+=(arc*step)[...,None]*normal[:,None,:]+(step*wave)[...,None]*bend[:,None,:]
    p+=(step*.09*np.sin(phase+t*9.23))[...,None]*tip[:,None,:]
    p[upper,:,1]=np.maximum(p[upper,:,1],root[upper,None,1]-limit[upper,None])
    radii=rng.uniform(.0053,.0097,(n,1))*(1.-.86*t**1.7)
    variation=np.where(part==2,1.32,np.where(sides,.89,.58))
    pale=rng.random(n)<np.clip(grey*variation,.0,.35)
    for light,select in ((False,~pale),(True,pale)):
        if np.any(select):
            yield light,packed(p[select],radii[select])
