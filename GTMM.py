import os
import shutil, natsort
import nibabel as nib
import numpy as np
# Folders
# folder0 = "/home/nv/Desktop/ams/IM"  # first set of nii.gz files
folder1 = "/home/nv/Desktop/Seg"  # first set of nii.gz files
# folder2 = "/home/nv/Desktop/PreSurgery/Li"  # first set of nii.gz files
# folder2 = "/home/nv/Desktop/TU"  # first set of nii.gz files
output_folder = "/home/nv/Desktop/Seg3"


os.makedirs(output_folder, exist_ok=True)

# Loop through folder1
for ii, file in enumerate(natsort.natsorted(os.listdir(folder1))):
    if file.lower().endswith(".nii.gz"):
        # file_path0 = os.path.join(folder0, file)
        file_path1 = os.path.join(folder1, file)
        # file_path2 = os.path.join(folder2, file)

        # Check if same filename exists in folder2
        if os.path.exists(file_path1):
            # img0 = nib.load(file_path0)
            img1 = nib.load(file_path1)
            # img2 = nib.load(file_path2)
            # print(img0.affine)
            # print(img1.affine)
            # print(img2.affine)

            # data0 = img0.get_fdata()
            data1 = img1.get_fdata()
            # data2 = img2.get_fdata()
            # print(data0.shape)
            # print(data1.shape)
            # print(data2.shape)
            # exit()

            data1[data1<=12]=0
            data1[data1>=13]=1



            # # # Compare shapes
            # if img1.shape == img1.shape:
            # summed_data = np.sum(data1, data2)
            # summed_data =  np.array(data1) + np.array(data2)
            # summed_data[summed_data>=2]=2
            # print(np.unique(summed_data))
            # exit()
            summed_img = nib.Nifti1Image(data1, img1.affine,  nib.Nifti1Header())
            nib.save(summed_img,os.path.join(output_folder, file))
            print(f"Saved summed image: {file}", ii)
    # if ii==10:
    #     break