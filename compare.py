import os
import shutil, natsort
import nibabel as nib

# Folders
folder1 = "/home/nv/Desktop/SARKIS_AMS/chemo/LV1"  # first set of nii.gz files
folder2 = "/home/nv/Desktop/SARKIS_AMS/chemo/TU3"  # second set of nii.gz files
output_folder = "/home/nv/Desktop/SARKIS_AMS/chemo/LV3"


os.makedirs(output_folder, exist_ok=True)

# Loop through folder1
for file in natsort.natsorted(os.listdir(folder1)):
    if file.lower().endswith(".nii.gz"):
        file_path1 = os.path.join(folder1, file)
        file_path2 = os.path.join(folder2, file)

        # Check if same filename exists in folder2
        if os.path.exists(file_path2):
            img1 = nib.load(file_path1)
            img2 = nib.load(file_path2)

            # Compare shapes
            if img1.shape == img2.shape:
                print(f"Moving: {file} (shape: {img1.shape})")
                shutil.move(file_path1, os.path.join(output_folder, file))

