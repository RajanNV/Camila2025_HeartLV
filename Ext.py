import os
import shutil

# Source and target directories
source_dir = "/media/nv/T9/PREOPCT/"
target_dir = "/home/nv/ALL_NIFTI"

# Create target folder if it doesn't exist
os.makedirs(target_dir, exist_ok=True)

# Walk through all folders and subfolders
for root, dirs, files in os.walk(source_dir):
    for file in files:
        if file.endswith(".nii") or file.endswith(".nii.gz"):
            src_path = os.path.join(root, file)

            dest_path = os.path.join(target_dir, file)

            # If file with same name exists, rename
            base, ext = os.path.splitext(file)
            counter = 1
            while os.path.exists(dest_path):
                if ext == ".gz":  # For .nii.gz
                    base2, ext2 = os.path.splitext(base)
                    dest_path = os.path.join(target_dir, f"{base2}_{counter}.nii.gz")
                else:
                    dest_path = os.path.join(target_dir, f"{base}_{counter}{ext}")
                counter += 1

            shutil.copy2(src_path, dest_path)  # or shutil.move() to move
            print(f"Copied: {src_path} -> {dest_path}")