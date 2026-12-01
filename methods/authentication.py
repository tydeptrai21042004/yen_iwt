from methods.geometry import *
from methods import bch
from methods.fastbch import fast
ANGLES=np.arange(-5,5.01,.5).tolist()

def decoded_candidates(scores, code, reliable=True):
    """Bounded Chase-I list, independent of the secret and true tag.

    Hard decision plus all nonempty flip subsets of the three least reliable
    bits. Every returned tag must still be checked using HMAC.
    """
    scores=np.asarray(scores, dtype=float)
    first=dec(scores,code)
    if first is not None: yield first
    if code!='bch' or not reliable: return
    weak=np.argsort(np.abs(scores),kind='stable')[:3]
    for mask in range(1,1<<len(weak)):
        z=scores.copy();idx=weak[[bool(mask & (1<<j)) for j in range(len(weak))]]
        z[idx]=np.where(z[idx]>0,-1.,1.)
        b=dec(z,code)
        if b is not None and (first is None or not np.array_equal(b,first)): yield b

def tag_matches(candidates,want):
    return any(hmac.compare_digest(np.packbits(b).tobytes(),want) for b in candidates)

def enc(bits,code):return bch.encode(bits) if code=='bch' else bits.copy() if code=='raw' else encode(bits,4)
def dec(s,code):return fast(s) if code=='bch' else (s>0).astype(np.uint8) if code=='raw' else decode(s,4)
def expected(k,rec,ids,code,cap,rho,key=KEY):
 U,V,S,alpha,n=k;pack=lambda a:np.ascontiguousarray(a,dtype='<f8').tobytes()
 msg=b'IWT-Schur-SVD-FSDS-v3|'+pack(U)+pack(V)+pack(S)+json.dumps([alpha,n,rec,code,cap,rho]).encode()+np.asarray(ids,dtype='<i4').tobytes()
 return hmac.digest(key,msg,'sha256')[:16]
def embed_sig(g,k,rec,code,cap,rho,key=KEY,direct_update=False,gap_min=40.,radius_min=.25,diagnostics=None,selection="stable",margin_model="gap"):
 y,c,b1,b2,a,x,z,r,th,gap,std,energy=g
 L=len(enc(np.zeros(128,dtype=np.uint8),code))
 sigma=np.linalg.svd(a,compute_uv=False)[:,0]
 stability=np.maximum(gap*r,1e-12)
 denominator=stability if margin_model=='gap' else np.maximum(sigma*r,1e-12)
 margin=np.maximum(.03,rho/denominator) if rho>1 else np.full(len(a),rho)
 beta=np.arcsin(np.minimum(margin,.99)/np.sqrt(2))
 cost=4*np.sin((abs(th-np.pi/4)+beta)/2)**2*energy
 p=np.arange(len(a));rr,cc=p//32,p%32
 valid=(r>=radius_min)&(gap>=gap_min)&(margin<=.25)&(rr>=2)&(rr<30)&(cc>=2)&(cc<30)
 eligible=np.flatnonzero(valid)
 pool=eligible[np.argsort(cost[eligible],kind='stable')[:max(L,int(np.ceil(cap*len(eligible))))]]
 # Uniform perturbation model: gap*radius is the stability proxy. The
 # low-cost pool bounds the worst-bit rotation cost. No true bits used.
 if selection=='stable':
  scale=max(float(np.median(cost[pool])),1e-12) if len(pool) else 1.
  norm=max(float(np.median(stability[pool])),1e-12) if len(pool) else 1.
  rank=stability[pool]/norm-cost[pool]/scale
 else: rank=std[pool]
 ids=pool[np.argsort(-rank,kind='stable')[:L]]
 if len(ids)!=L:raise ValueError(f'capacity: {len(ids)} eligible, {L} required')
 ids=ids[np.random.default_rng(81023).permutation(L)]
 bits=np.unpackbits(np.frombuffer(expected(k,rec,ids,code,cap,rho,key),dtype=np.uint8));coded=enc(bits,code);t=np.where(coded==1,np.minimum(th[ids],np.pi/4-beta[ids]),np.maximum(th[ids],np.pi/4+beta[ids]));tx=np.copysign(r[ids]*np.cos(t),x[ids]);tz=np.copysign(r[ids]*np.sin(t),z[ids]);phi=np.arctan2(x[ids]*tz-z[ids]*tx,x[ids]*tx+z[ids]*tz);co=np.cos(phi)[:,None];si=np.sin(phi)[:,None];out=a.copy();out[ids,1]=co*a[ids,1]-si*a[ids,2];out[ids,2]=si*a[ids,1]+co*a[ids,2];
 if direct_update:
  uu,ss,vv=np.linalg.svd(a[ids]);uu[:,1,0]=tx;uu[:,2,0]=tz;out[ids]=(uu*ss[:,None,:])@vv
 if diagnostics is not None:
  G=np.broadcast_to(np.eye(4),(L,4,4)).copy();G[:,1,1]=G[:,2,2]=co[:,0];G[:,1,2]=-si[:,0];G[:,2,1]=si[:,0]
  actual=np.sum((out[ids]-a[ids])**2,axis=(1,2));pred=4*np.sin(phi/2)**2*energy[ids]
  diagnostics.update(pre_rounding_min_signed_margin=float(np.min((2*coded.astype(float)-1)*(np.cos(t)-np.sin(t)))),pre_rounding_mean_signed_margin=float(np.mean((2*coded.astype(float)-1)*(np.cos(t)-np.sin(t)))),eligible=len(eligible),pool=len(pool),orth_max=float(np.max(np.linalg.norm(G.transpose(0,2,1)@G-np.eye(4),axis=(1,2)))),spectrum_rel_max=float(np.max(np.linalg.norm(np.linalg.svd(out[ids],compute_uv=False)-np.linalg.svd(a[ids],compute_uv=False),axis=1)/np.maximum(np.linalg.norm(a[ids],axis=(1,2)),1e-12))),distortion_residual_max=float(np.max(abs(actual-pred))),cost_sum=float(actual.sum()),worst_bit_cost_sum=float(cost[ids].sum()),stability_min_selected=float(stability[ids].min()),stability_mean_selected=float(stability[ids].mean()),gap_min_selected=float(gap[ids].min()))
 im=rgb(iw((iw((unblocks(out),*b2[1:]),False),*b1[1:]),False),c);return im,ids,bits,coded
def score_grid(im,ids,angles=ANGLES):
 y=Image.fromarray(color(im)[0].clip(0,255).astype(np.uint8));out=[]
 for angle in angles:
  z=np.asarray(y if angle==0 else y.rotate(angle,resample=Image.Resampling.BILINEAR),dtype=np.float64)
  ll=z.reshape(128,4,128,4).sum(axis=(1,3))/4
  u,_,_=np.linalg.svd(blocks(ll)[ids]);x,v=abs(u[:,1,0]),abs(u[:,2,0]);out.append((x-v)/np.maximum(np.hypot(x,v),1e-12))
 return np.stack(out)
def verify_grid(im,ids,code,want,coded=None):
 s=score_grid(im,ids);ok=[];raw=[]
 for a,z in zip(ANGLES,s):
  if tag_matches(decoded_candidates(z,code),want):ok.append(a)
  if coded is not None:raw.append(float(np.mean((z>0)!=coded)))
 chosen=min(ok,key=lambda a:(abs(a),a)) if ok else None
 return chosen,raw[ANGLES.index(0)] if raw else None,raw[ANGLES.index(chosen)] if raw and chosen is not None else None,len(ok)
def verify(im,k,rec,ids,key,code="bch",cap=.4,tau=40):
 """Full fixed-grid verification. Does not use original signature bits."""
 angle,_,_,_=verify_grid(im,ids,code,expected(k,rec,ids,code,cap,tau,key))
 return angle is not None,angle
