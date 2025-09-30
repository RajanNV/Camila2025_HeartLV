import os
import shutil, natsort
import nibabel as nib
import numpy as np
# Folders
# folder0 = "/home/nv/Desktop/ams/IM"
folder1 = "/home/nv/Desktop/Seg1"
folder2 = "/home/nv/Desktop/Seg2"
output_folder = "/home/nv/Desktop/CCDSeg"


os.makedirs(output_folder, exist_ok=True)
for ii, file in enumerate(natsort.natsorted(os.listdir(folder1))):
    if file.lower().endswith(".nii.gz"):
        file_path1 = os.path.join(folder1, file)
        file_path2 = os.path.join(folder2, file)

        # Check if same filename exists in folder2
        if os.path.exists(file_path1):
            img1 = nib.load(file_path1)
            img2 = nib.load(file_path2)
            data1 = img1.get_fdata()
            data2 = img2.get_fdata()
            data2[data2>=1]=2



            # # # Compare shapes
            # if img1.shape == img1.shape:
            # summed_data = np.sum(data1, data2)
            summed_data =  np.array(data1) + np.array(data2)
            summed_data[summed_data>=2]=2
            print(np.unique(summed_data))
            summed_img = nib.Nifti1Image(summed_data, img1.affine,  nib.Nifti1Header())
            nib.save(summed_img,os.path.join(output_folder, file))
            print(f"Saved summed image: {file}", ii)
    # if ii==10:
    #     break