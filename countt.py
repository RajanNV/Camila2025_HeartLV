import os

source_dir = "/media/nv/T9/PREOPCT/"
nifti_count = 0

for root, dirs, files in os.walk(source_dir):
    for file in files:
        if file.endswith(".nii") or file.endswith(".nii.gz"):
            nifti_count += 1

print(f"Total NIfTI files: {nifti_count}")