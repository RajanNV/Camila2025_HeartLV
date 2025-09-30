from unet_encoder_decoder import UNet
import os, torch, natsort, monai, time
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from monai.data import list_data_collate, DataLoader
from monai.transforms import ( EnsureChannelFirstd, Compose, LoadImaged, ScaleIntensityd, Resized)
from glob import glob
from scipy.spatial.distance import cdist
import skimage.transform as skTrans
from scipy.ndimage import label
from monai.transforms import KeepLargestConnectedComponent



def make_seg_dataloader(datatype='ALL', batch_size=4, num_workers=2):

    echo_test_img = natsort.natsorted(glob(os.path.join('EchoNet', 'IMA', '*.nii.gz')))
    echo_test_gt = natsort.natsorted(glob(os.path.join('EchoNet', 'GT', '*.nii.gz')))
    echo_test_img = [f for f in echo_test_img ][15746:]
    echo_test_gt = [f for f in echo_test_gt][15746:]
    echo_test_set = []
    for i in range(len(echo_test_img)):
        file = echo_test_img[i]
        gt = echo_test_gt[i]
        nifti_img = nib.load(file)
        echo_test_set.append({"img": file, "gt": gt, "affine": nifti_img.affine, "name":os.path.basename(file).replace('.nii.gz', ''), "og_size": nifti_img.shape})


    cam_test_img = natsort.natsorted(glob(os.path.join('CAMUS', 'IMA', '*.nii.gz')))
    cam_test_gt = natsort.natsorted(glob(os.path.join('CAMUS', 'GT', '*.nii.gz')))
    cam_test_img = [f for f in cam_test_img][1800:]
    cam_test_gt = [f for f in cam_test_gt][1800:]
    cam_test_set = []
    for i in range(len(cam_test_img)):
        file = cam_test_img[i]
        gt = cam_test_gt[i]
        nifti_img = nib.load(file)
        cam_test_set.append(
            {"img": file, "gt": gt, "affine": nifti_img.affine, "name": os.path.basename(file).replace('.nii.gz', ''),
             "og_size": nifti_img.shape})


    rh_test_img = natsort.natsorted(glob(os.path.join('RH', 'IMA', '*.nii.gz')))
    rh_test_gt = natsort.natsorted(glob(os.path.join('RH', 'GT', '*.nii.gz')))
    rh_test_img = [f for f in rh_test_img][8766:]
    rh_test_gt = [f for f in rh_test_gt][8766:]
    rh_test_set = []
    for i in range(len(rh_test_img)):
        file = rh_test_img[i]
        gt = rh_test_gt[i]
        nifti_img = nib.load(file)
        rh_test_set.append({"img": file, "gt": gt, "affine": nifti_img.affine, "name":os.path.basename(file).replace('.nii.gz', ''), "og_size": nifti_img.shape})


    if datatype == 'CAM': test_set = cam_test_set
    elif datatype == 'ECHO': test_set = echo_test_set
    elif datatype == 'RH': test_set = rh_test_set
    else:
        test_set = []
        test_set.extend(cam_test_set)
        test_set.extend(echo_test_set)
        test_set.extend(rh_test_set)


    test_transforms = Compose([
            LoadImaged(keys=["img", "gt"]),
            EnsureChannelFirstd(keys=["img", "gt"]),
            Resized(keys=["img"], spatial_size=(256, 256), mode="linear"),
            # Resized(keys=["gt"], spatial_size=(256, 256), mode="nearest"),
            ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0), ])

    test_ds = monai.data.Dataset(data=test_set, transform=test_transforms)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=list_data_collate)
    return test_loader, test_ds


def dice_score(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    return (2*np.abs(intersection))/(np.abs(pred_mask).sum() + np.abs(gt_mask).sum())

def IOU(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0: return float(intersection == 0)
    return np.abs(intersection)/np.abs(union)

# def hausdorff_95(pred_mask, gt_mask):
#     if np.any(pred_mask > 0) and  np.any(gt_mask > 0):
#         hd95= monai.metrics.compute_hausdorff_distance(pred_mask, gt_mask, include_background=False,  distance_metric='euclidean', percentile=95)
#     return hd95

# def hausdorff_95(pred_mask, gt_mask):
#     pred_points = np.argwhere(pred_mask)
#     gt_points = np.argwhere(gt_mask)
#
#     if len(pred_points) == 0 or len(gt_points) == 0:
#         return np.inf
#
#     dists_pred_to_gt = cdist(pred_points, gt_points)
#     dists_gt_to_pred = cdist(gt_points, pred_points)
#
#     forward_min_dists = dists_pred_to_gt.min(axis=1)
#     backward_min_dists = dists_gt_to_pred.min(axis=1)
#
#     all_dists = np.concatenate([forward_min_dists, backward_min_dists])
#     hd95 = np.percentile(all_dists, 95)
#     return hd95


def hausdorff_95(pred_mask, gt_mask):
    pred_points = np.array(np.where(pred_mask == 1)).T
    gt_points = np.array(np.where(gt_mask == 1)).T
    if pred_points.size == 0 or gt_points.size == 0:
        return np.nan

    # Compute pairwise distances pred -> gt and gt -> pred
    dist_pred_to_gt = cdist(pred_points, gt_points, metric='euclidean')
    dist_gt_to_pred = cdist(gt_points, pred_points, metric='euclidean')

    # For each pred point, find the closest gt point distance
    min_dist_pred_gt = np.min(dist_pred_to_gt, axis=1)
    # For each gt point, find the closest pred point distance
    min_dist_gt_pred = np.min(dist_gt_to_pred, axis=1)

    # Calculate the 95th percentile distances
    hd95_pred_gt = np.percentile(min_dist_pred_gt, 95)
    hd95_gt_pred = np.percentile(min_dist_gt_pred, 95)

    # Return the max of the two (symmetric distance)
    hd95 = max(hd95_pred_gt, hd95_gt_pred)
    return hd95


def test_seg(dataset_name, model_base_path, num_workers=4, base_path="saved_cvs"):
    test_loader, _ = make_seg_dataloader(datatype=dataset_name, batch_size=1, num_workers=num_workers)
    output_path = os.path.join(base_path,dataset_name)
    if not os.path.exists(output_path):
        print(f'Making {output_path} folder')
        os.makedirs(output_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pth_file = model_base_path+'.pth'

    name = os.path.basename(pth_file)
    init_f = int(name.split("_")[-3])

    model = UNet(in_channels=1, out_channels=1, init_features=init_f)
    model.to(device)
    checkpoint = torch.load(pth_file, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    # models.append((name, model))


    model_metrics = {name: {"dice": [], "iou": [], "haus": [],"inf_time": [], "haus_inf":0,  "count": 0 } }


    with torch.no_grad():
        idx = 0
        for data in test_loader:
            images, labels = data["img"].to(device), data["gt"].to(device)
            labels_np = labels.cpu().numpy().astype(np.uint8)
            affine = data["affine"][0]
            filename = data["name"][0]
            original_shape = tuple(int(s) for s in data["og_size"])

            start_time = time.time()
            preds = model(images)
            inf_time = time.time() - start_time
            preds = torch.sigmoid(preds) > 0.5
            lcc = KeepLargestConnectedComponent(applied_labels=None, connectivity=2)
            preds1 = lcc(preds.int())
            preds_np = np.squeeze(preds1.cpu().numpy().astype(np.uint8))
            resized_pred_mask = skTrans.resize(preds_np, original_shape, order=0, preserve_range=True)
            labeled_array, num_components = label(resized_pred_mask)
            resized_pred_mask[resized_pred_mask >= 0.5] = 1
            resized_pred_mask[resized_pred_mask < 0.5] = 0
            print(f"Batch {idx + 1}/{len(test_loader)}, -----------------{num_components} ------------------------------------{np.unique(resized_pred_mask)}")
            nifti_pred = nib.Nifti1Image(resized_pred_mask, affine)
            clean_name = os.path.splitext(name)[0]

            save_pred_dir = os.path.join(output_path, f"{clean_name}_predictions")
            os.makedirs(save_pred_dir, exist_ok=True)

            save_path_gt = os.path.join(save_pred_dir, f"{filename}_pred.nii.gz")
            nib.save(nifti_pred, save_path_gt)
            pred_mask = resized_pred_mask.astype(np.uint8)
            gt_mask = np.squeeze(labels.astype(np.uint8))
            model_metrics[name]["dice"].append(dice_score(pred_mask, gt_mask))
            model_metrics[name]["iou"].append(IOU(pred_mask, gt_mask))

            # Hausdorff
            haus_val = hausdorff_95(pred_mask, gt_mask)
            if np.isinf(haus_val):
                model_metrics[name]["haus_inf"] += 1
                model_metrics[name]["haus"].append(np.nan)
            else:
                model_metrics[name]["haus"].append(haus_val)

            model_metrics[name]["inf_time"].append(inf_time)
            model_metrics[name]["count"] += 1
            idx += 1

            # Save per-image CSV for each model
        for name, metrics in model_metrics.items():
            if metrics["count"] == 0:
                continue

            per_image_df = pd.DataFrame({"Dice": np.round(metrics["dice"], 4), "IoU": np.round(metrics["iou"], 4),
                                         "Hausdorff": np.round(metrics["haus"], 4),
                                         "Inf_time": np.round(metrics["inf_time"], 4)})

            clean_name = os.path.splitext(name)[0]
            per_model_csv_path = os.path.join(output_path, f"{clean_name}.csv")
            per_image_df.to_csv(per_model_csv_path, index=False)
            print(f"Saved per-image metrics for {clean_name} to {per_model_csv_path}")


if __name__ == '__main__':
    model_path ='/home/nv/offline_code/test/model'
    save_folder = 'test'
    for model in os.listdir(model_path):
        model1= model.rsplit('.', 1)[0]
        print(model1)
        test_seg('RH', os. path.join(model_path, model1), num_workers=4, base_path=save_folder)