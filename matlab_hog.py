"""Independent implementation of 64x64 grayscale MATLAB-style HOG for model parity research.
Based on numerical HOG technique: central gradients, Gaussian spatial weighting,
tri-linear bin voting, and per-block L2-Hys. Does not depend on trained labels.
"""
import numpy as np

def matlab_hog(img):
    x=img.astype(np.float32)
    gx=np.empty_like(x);gy=np.empty_like(x)
    gx[:,1:-1]=x[:,2:]-x[:,:-2]
    gx[:,0]=x[:,1]-x[:,0];gx[:,-1]=x[:,-1]-x[:,-2]
    gy[1:-1,:]=x[2:,:]-x[:-2,:]
    gy[0,:]=x[1,:]-x[0,:];gy[-1,:]=x[-1,:]-x[-2,:]
    mag=np.hypot(gx,gy)
    theta=(np.degrees(np.arctan2(-gy,gx)) % 180).astype(np.float32)
    # MATLAB-oriented bins centered at 10,30,... 170 degrees
    idx0=np.floor(theta/20 - .5).astype(np.int32)
    wx=theta/20 - .5 - idx0
    ix0=idx0%9;ix1=(idx0+1)%9
    yy,xx=np.mgrid[.5:16.5:1,.5:16.5:1]
    # Cell positions: (row,col) [0,0],[1,0],[0,1],[1,1]
    cell_y=(yy-4.)/8.; cell_x=(xx-4.)/8.
    ys=np.floor(cell_y).astype(np.int32); xs=np.floor(cell_x).astype(np.int32)
    dy=cell_y-ys;dx=cell_x-xs
    # gaussian weight fspecial('gaussian',[16,16],8)
    gy_g, gx_g=np.mgrid[0:16,0:16].astype(float)
    gw=np.exp(-((gy_g-7.5)**2+(gx_g-7.5)**2)/(2*8.**2))
    gw=gw/gw.sum()
    result=[]
    for by in range(7):
        for bx in range(7):
            m=mag[by*8:by*8+16,bx*8:bx*8+16]*gw
            h=np.zeros((9,2,2),dtype=np.float64)
            lo=ix0[by*8:by*8+16,bx*8:bx*8+16]
            hi=ix1[by*8:by*8+16,bx*8:bx*8+16]
            strength0=m*(1-wx[by*8:by*8+16,bx*8:bx*8+16])
            strength1=m*wx[by*8:by*8+16,bx*8:bx*8+16]
            for y_off in (0,1):
              for x_off in (0,1):
                cellrow=ys+y_off;cellcol=xs+x_off
                valid=(cellrow>=0)&(cellrow<2)&(cellcol>=0)&(cellcol<2)
                spatial=((1-dy) if y_off==0 else dy)*((1-dx) if x_off==0 else dx)
                cy=cellrow[valid];cx=cellcol[valid]
                np.add.at(h,(lo[valid],cy,cx),(strength0*spatial)[valid])
                np.add.at(h,(hi[valid],cy,cx),(strength1*spatial)[valid])
            arr=h.flatten(order='F')
            arr/=np.linalg.norm(arr)+np.finfo('float32').eps
            arr=np.minimum(arr,.2)
            arr/=np.linalg.norm(arr)+np.finfo('float32').eps
            result.append(arr)
    return np.asarray(result, dtype=np.float64).reshape(7,7,36).transpose(1,0,2).ravel()

if __name__=='__main__':
 from pathlib import Path
 from scipy.io import loadmat
 x=loadmat(Path(__file__).resolve().parent / 'models' / 'BioVisionExport.mat',variable_names=['validationProcessedEyes','validationHOGs'])
 for i in range(x['validationProcessedEyes'].shape[2]):
  y=matlab_hog(x['validationProcessedEyes'][:,:,i]);ref=x['validationHOGs'][i]
  print(i, 'relative', np.linalg.norm(y-ref)/np.linalg.norm(ref), 'cos', y@ref/(np.linalg.norm(y)*np.linalg.norm(ref)))
  print('ref',ref[:9].round(3),'computed',y[:9].round(3))
