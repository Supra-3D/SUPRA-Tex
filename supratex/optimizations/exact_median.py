"""Exact square median evaluated only where the final gate can reject pixels.

No separable/approximate median, quantization, or changed border convention.
NumPy symmetric padding equals scipy.ndimage's default half-sample reflect.
"""
import numpy as np
from numba import njit,prange

@njit(parallel=True,cache=True)
def _selected(padded, ys, xs, size):
    out=np.empty(len(ys),dtype=np.float32)
    n=size*size;middle=n//2
    for i in prange(len(ys)):
        values=np.empty(n,dtype=np.float32)
        at=0
        for dy in range(size):
            for dx in range(size):
                values[at]=padded[ys[i]+dy,xs[i]+dx];at+=1
        out[i]=np.partition(values,middle)[middle]
    return out

def selected_median(array,mask,size):
    assert array.dtype==np.float32 and np.isfinite(array).all()
    assert size>0 and size%2==1 and mask.shape==array.shape
    ys,xs=np.nonzero(mask)
    padded=np.pad(array,size//2,mode='symmetric')
    return _selected(padded,ys,xs,size)
