import SimpleITK as sitk

def match_segmentation_to_image(image_path, seg_path, output_path):
    # Load reference image and segmentation
    image = sitk.ReadImage(image_path)
    seg = sitk.ReadImage(seg_path)

    # Force segmentation to have the same geometry as the image
    seg.CopyInformation(image)

    # Save new segmentation
    sitk.WriteImage(seg, output_path)
    print(f"✅ Segmentation saved to {output_path}")



match_segmentation_to_image(
 "/home/nv/Desktop/SARKIS_AMS/chemo/LV1/84_0.nii.gz","/home/nv/Desktop/SARKIS_AMS/chemo/IM/84_0.nii.gz",
    "/home/nv/Desktop/SARKIS_AMS/chemo/84_0.nii.gz")
