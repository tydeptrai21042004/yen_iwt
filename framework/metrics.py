import numpy as np
from methods.transforms import psnr,nc
from skimage.metrics import structural_similarity
def quality(im,out):return float(psnr(im,out)),float(structural_similarity(im,out,channel_axis=2,data_range=255))
def metrics(w,ws):
 ns=[nc(w,z) for z in ws];cl=[nc(w,np.clip(z,0,255)) for z in ws]
 return dict(ber_threshold=float(np.mean([np.mean((w>=128)!=(z>=128)) for z in ws])),mae=float(np.mean([np.mean(abs(w-np.clip(z,0,255))) for z in ws])),nc=float(np.mean(ns)),nc_clipped=float(np.mean(cl)),rmse=float(np.mean([np.sqrt(np.mean((w-z)**2)) for z in ws])),**{f'nc_{name}':v for name,v in zip(('LL','LH','HL','HH') if len(ws)==4 else ('single',),ns)})
