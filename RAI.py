import nibabel as nib
from nibabel.orientations import axcodes2ornt, io_orientation,ornt_transform, apply_orientation, inv_ornt_aff
import os

import nibabel as nib
from nibabel.orientations import axcodes2ornt, io_orientation, apply_orientation, inv_ornt_aff

def force_to_RPI(input_path, output_path):
    img = nib.load(input_path)
    data = img.get_fdata()
    affine = img.affine

    # Detect current orientation
    current_ornt = io_orientation(affine)
    print("Current orientation:", nib.orientations.ornt2axcodes(current_ornt))

    # Desired orientation
    target_ornt = axcodes2ornt(('R', 'P', 'I'))

    # Compute transform from current to RPI
    transform = ornt_transform(current_ornt, target_ornt)

    # Apply transformation to data
    new_data = apply_orientation(data, transform)

    # Create a new affine that matches RPI orientation exactly
    # Keep voxel size from original
    voxel_sizes = nib.affines.voxel_sizes(affine)
    new_affine = nib.orientations.inv_ornt_aff(target_ornt, new_data.shape)
    new_affine[:3, :3] *= voxel_sizes  # scale by voxel size
    print("Current orientation:", nib.orientations.ornt2axcodes(io_orientation(new_affine)))

    # Save new file
    new_img = nib.Nifti1Image(new_data, new_affine)
    nib.save(new_img, output_path)
    print(f"Saved RPI image: {output_path}")

# Example usage


# Example usage
input_file = "/home/nv/Desktop/SARKIS_AMS/chemo/LV/84_0.nii.gz"   # or your image file
output_file = "/home/nv/Desktop/SARKIS_AMS/chemo/LV1/84_0.nii.gz"
force_to_RPI(input_file, output_file)