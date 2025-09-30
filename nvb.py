import numpy as np
import nibabel as nib
import os, natsort

path= "/home/nv/Desktop/SARKIS_AMS/chemo_new/LV3"
path1= "/home/nv/Desktop/SARKIS_AMS/chemo_new/LV1"

for file in natsort.natsorted(os.listdir(path)):
    img = nib.load(os.path.join(path, file))
    volume =  img.get_fdata()
    shap = volume.shape
    shap2= shap[2]
    # vol1 = np.zeros(volume.shape)
    vol1=np.rot(volume, k=1, axis=(0,1))

    # frames=[]
    # for j in range(0, shap2):
    #     vol= volume[ : ,  : , j]
    #     frames.append(vol)
    #
    # for i, fra in enumerate(frames):
    #     rotframe=np.flip(fra,  axis=1)
    #     vol1[ : ,  : , shap2-1-i]=fra

    data3 = nib.Nifti1Image(vol1, img.affine, nib.Nifti1Header())
    nib.save(data3, os.path.join(path1, file))
    exit()
