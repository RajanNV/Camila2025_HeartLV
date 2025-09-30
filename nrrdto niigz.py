import SimpleITK as sitk
import os

# Folder containing .nrrd files
input_folder = "/home/nv/Desktop/SARKIS_AMS/preop tumors/necrosis"

for filename in os.listdir(input_folder):
    if filename.lower().endswith(".nrrd"):
        nrrd_path = os.path.join(input_folder, filename)

        # Read NRRD
        image = sitk.ReadImage(nrrd_path)
        base = os.path.splitext(filename)[0]
        nii_path = os.path.join(input_folder, base + ".nii.gz")
        sitk.WriteImage(image, nii_path)
        print(f"Converted: {nrrd_path} → {nii_path}")