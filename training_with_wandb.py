# In current folder run in terminal: tensorboard --logdir=runs
from unet_encoder_decoder import UNet
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use a non-GUI backend BEFORE importing pyplot
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import monai
from monai.metrics import DiceMetric
from monai.data import create_test_image_2d, list_data_collate, decollate_batch, DataLoader
from monai.transforms import (
    Activations,
    EnsureChannelFirstd,
    AsDiscrete,
    Compose,
    LoadImaged,
    ScaleIntensityd,
    Resized,
    RandCoarseDropoutd,
    RandRotated,
    RandAffined,
    RandFlipd,
    RandScaleCropd,
    RandBiasFieldd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandZoomd,
    RandAdjustContrastd,
    Rand2DElasticd,
    ToTensord,
)
# from monai.visualize import plot_2d_or_3d_image
import nibabel as nib
import cv2
from glob import glob
import time
import wandb
import natsort

"""
Things to inklude:
- all 3 datasets with at least 2 of them --> 4 dataset combinations
- 3 loss functions: Dice loss, BCE & compination
- different metric variants: init feature map size, Batch size, Learning rate
- dice score for validation
"""


def initialize_wandb(lr, init_fm, loss_fc, run_name, small_test):
    '''Initialize wandb with or without plot name'''
    if small_test:
        print("running small test")
        wandb.init(project='Master-experiment1-small_test', name=f'{run_name}', config={
            'lr': lr,
            'init_fm': init_fm,
            'loss_fc': loss_fc
        })
    else: #post-Master-training_new-EchoNet
        wandb.init(project='post-Master_new-training', name=f'{run_name}', config={
            'lr': lr,
            'init_fm': init_fm,
            'loss_fc': loss_fc
        })


def make_dataloader(CAM=True, ECHO=True, RH=True, batch_size=4, num_workers=4, small_test=False):
    if ECHO:
        # Sampling echonet files
        echo_path = 'Echonet_saved_frames'
        echo_train_files = natsort.natsorted(glob(os.path.join(echo_path, 'train', '*.nii.gz')))
        echo_train_img = [f for f in echo_train_files if 'gt.nii' not in f]
        echo_train_gt = [f for f in echo_train_files if 'gt.nii' in f]

        echo_val_files = natsort.natsorted(glob(os.path.join(echo_path, 'val', '*.nii.gz')))
        echo_val_img = [f for f in echo_val_files if 'gt.nii' not in f]
        echo_val_gt = [f for f in echo_val_files if 'gt.nii' in f]

        echo_train_set = [{"img": img, "gt": gt} for img, gt in zip(echo_train_img[:13085], echo_train_gt[:13085])]
        echo_val_set = [{"img": img, "gt": gt} for img, gt in zip(echo_val_img, echo_val_gt)]
        echo_val_set.extend([{"img": img, "gt": gt} for img, gt in zip(echo_train_img[13085:13126], echo_train_gt[13085:13126])])
    else:
        echo_train_set, echo_val_set = [], []

    if CAM:
        # Sampling camus files
        camus_path = os.path.join('camus_dataset', 'database_nifti')
        patient_folders = natsort.natsorted(glob(os.path.join(camus_path, "patient*")))
        camus_images = []
        camus_gt = []
        for patient_folder in patient_folders:
            nii_files = (natsort.natsorted(glob(os.path.join(patient_folder, "*.nii.gz"))))
            for file in nii_files:
                if ("half_sequence" not in file) and ("_gt.nii.gz" not in file):
                    camus_images.append(file)
                    gt_path = file.replace('.nii.gz', '_gt.nii.gz')
                    gt_path = gt_path.replace('camus_dataset', 'camus_dataset_binary')
                    camus_gt.append(gt_path)
        camus_train_set = [{"img": img, "gt": gt} for img, gt in zip(camus_images[:1500], camus_gt[:1500])]
        camus_val_set = [{"img": img, "gt": gt} for img, gt in zip(camus_images[1500:1900], camus_gt[1500:1900])]
    else:
        camus_train_set, camus_val_set = [], []

    if RH:
        RH_path = 'RH_saved_frames'
        RH_img = natsort.natsorted(glob(os.path.join(RH_path, '*_img.nii.gz')))
        RH_gt = natsort.natsorted(glob(os.path.join(RH_path, '*_gt.nii.gz')))

        RH_train_set = [{"img": img, "gt": gt} for img, gt in zip(RH_img[:7305], RH_gt[:7305])]
        RH_val_set = [{"img": img, "gt": gt} for img, gt in zip(RH_img[7305:8766], RH_gt[7305:8766])]
    else:
        RH_train_set, RH_val_set = [], []

    # Interleave train and validation datasets
    train_set = []
    val_set = []
    if small_test:
        if len(camus_train_set) > 1: train_set.extend(camus_train_set[:160])
        if len(echo_train_set) > 1: train_set.extend(echo_train_set[:160])
        if len(RH_train_set) > 1: train_set.extend(RH_train_set[:160])

        if len(camus_val_set) > 1: val_set.extend(camus_val_set[:32])
        if len(echo_val_set) > 1: val_set.extend(echo_val_set[:32])
        if len(RH_val_set) > 1: val_set.extend(RH_val_set[:32])
    else:
        train_set.extend(camus_train_set)
        train_set.extend(echo_train_set)
        train_set.extend(RH_train_set)

        val_set.extend(camus_val_set)
        val_set.extend(echo_val_set)
        val_set.extend(RH_val_set)

    """print(f'Training set size: {len(train_set)}')
    for i in range(len(train_set)):
        print(f'{i}: {train_set[i]}')

    print(f'Validation set size: {len(val_set)}')
    for i in range(len(val_set)):
        print(f'{i}: {val_set[i]}')
    exit()"""

    # Define transforms for image and segmentation
    train_transforms = Compose(
        [LoadImaged(keys=["img", "gt"]),
         EnsureChannelFirstd(keys=["img", "gt"]),
         RandGaussianNoised(keys=["img"], mean=0.0, std=0.1, prob=0.3),
         RandGaussianSmoothd(keys=["img"], sigma_x=(0.5, 1.5), sigma_y=(0.5, 1.5), sigma_z=(0.5, 1.5), prob=0.2),
         RandRotated(keys=["img", "gt"], range_x=3.1415 * 2, prob=0.5, mode=("bilinear", "nearest")),
         RandAffined(keys=["img", "gt"], rotate_range=[0, 0, 3.1415 * 2], scale_range=(0.0, 0.1), prob=0.5, mode=("bilinear", "nearest")),
         RandScaleCropd(keys=["img", "gt"], roi_scale=(0.7, 1.2), max_roi_scale=1.5, random_center=True, random_size=True),
         RandFlipd(keys=["img", "gt"], spatial_axis=0, prob=0.5),
         RandBiasFieldd(keys=["img"], degree=3, coeff_range=(0.0, 0.1), prob=0.5),
         RandZoomd(keys=["img", "gt"], min_zoom=0.8, max_zoom=1.2, mode=("bilinear", "nearest"), prob=0.5),
         RandCoarseDropoutd(keys=["img"], holes=5, spatial_size=(16, 16), max_holes=8, fill_value=0, prob=0.5),
         RandAdjustContrastd(keys=["img"], prob=0.6),
         Rand2DElasticd(keys=["img", "gt"], spacing=(20, 20), magnitude_range=(0, 1), prob=0.6,
                        rotate_range=(-0.5, 0.5), mode=("bilinear", "nearest"), ),
         Resized(keys=["img"], spatial_size=(256, 256), mode='linear'),
         Resized(keys=["gt"], spatial_size=(256, 256), mode='nearest'),
         ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0)])


    val_transforms = Compose(
        [LoadImaged(keys=["img", "gt"]),
         EnsureChannelFirstd(keys=["img", "gt"]),
         Resized(keys=["img"], spatial_size=(256, 256), mode="linear"),
         Resized(keys=["gt"], spatial_size=(256, 256), mode="nearest"),
         ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0)])

    # Create a training data loader
    # train_ds = monai.data.CacheDataset(data=train_set, transform=train_transforms, num_workers=12)
    train_ds = monai.data.Dataset(data=train_set, transform=train_transforms)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers,
                              collate_fn=list_data_collate,
                              pin_memory=True, )

    # create a validation data loader CaucheDataset
    # val_ds = monai.data.CacheDataset(data=val_set, transform=val_transforms, num_workers=6)
    val_ds = monai.data.Dataset(data=val_set, transform=val_transforms)
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=4, collate_fn=list_data_collate, pin_memory=True)

    """for batch_data in train_loader:
        inputs, labels = batch_data["img"], batch_data["gt"]
        print(f'labels shape: {labels.shape}, labels unique: {np.unique(labels)}')
    exit()"""

    return train_loader, val_loader, train_ds, val_ds


def log_2d_or_3d_image_to_wandb(tensor, epoch, tag="image", index=0):
    """
    Logs a 2D image or a slice from a 3D volume to Weights & Biases.

    Args:
        tensor (torch.Tensor): Shape (B, C, H, W) or (B, C, D, H, W)
        epoch (int): Current epoch
        tag (str): Tag name for wandb
        index (int): Batch index to log
    """
    import wandb
    import matplotlib.pyplot as plt

    tensor = tensor[index].detach().cpu().numpy()

    if tensor.ndim == 3:  # (C, H, W)
        image_np = np.squeeze(tensor)
    elif tensor.ndim == 4:  # (C, D, H, W)
        # Pick center slice along depth
        c, d, h, w = tensor.shape
        mid_slice = d // 2
        image_np = tensor[:, mid_slice, :, :]
        image_np = np.squeeze(image_np)
    else:
        raise ValueError(f"Unsupported tensor shape: {tensor.shape}")

    # Plot as grayscale or RGB if needed
    plt.figure(figsize=(5, 5))
    if image_np.ndim == 2:
        plt.imshow(image_np, cmap='gray')
    elif image_np.ndim == 3 and image_np.shape[0] == 3:
        plt.imshow(np.transpose(image_np, (1, 2, 0)))
    else:
        plt.imshow(image_np[0], cmap='gray')  # Default to first channel
    plt.axis("off")
    plt.title(f"{tag}_epoch_{epoch}")
    plt.tight_layout()

    # Log to wandb
    wandb.log({f"{tag}_epoch_{epoch}": wandb.Image(plt.gcf())})
    plt.close()


def plot_overlay(image, label, prediction, epoch, tag="overlay", index=0):
    """
    image: Input image tensor (BxCxHxW)
    label: Ground truth tensor (Bx1xHxW)
    prediction: Model prediction tensor (Bx1xHxW)
    epoch: Current epoch
    tag: Custom name for logging
    index: Index of the sample to visualize
    """

    # Convert tensors to numpy and squeeze
    image_np = image[index].cpu().numpy().squeeze()
    label_np = label[index].cpu().numpy().squeeze()
    prediction_np = prediction[index].cpu().numpy().squeeze()

    if image_np.ndim == 3 and image_np.shape[0] == 3:
        image_np = image_np.transpose(1, 2, 0)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(image_np, cmap='gray')
    ax[0].set_title('Original Image')

    ax[1].imshow(image_np, cmap='gray', alpha=0.7)
    ax[1].imshow(label_np, cmap='jet', alpha=0.5)
    ax[1].set_title('Ground Truth Overlay')

    ax[2].imshow(image_np, cmap='gray', alpha=0.7)
    ax[2].imshow(prediction_np, cmap='jet', alpha=0.5)
    ax[2].set_title('Prediction Overlay')

    for a in ax:
        a.axis('off')

    plt.tight_layout()

    # Log the figure to W&B
    wandb.log({f"{tag}_epoch_{epoch}": wandb.Image(fig)})

    plt.close(fig)


def train_model(params, init_fm, lr, loss_fc, CAM, ECHO, RH, out_path, small_test):
    '''
    :param init_fm: Initial size of feature map for U-Net model
    :param lr: Learning rate during training
    :param loss_fc: Loss function during training
    :param CAM: Boolean for using camus dataset
    :param ECHO: Boolean for using echonet-dynamics dataset
    :param RH: Boolean for using RH-LV dataset
    '''
    start_time = time.time()
    # Creating model name
    model_name = ""
    if CAM: model_name += "CAM_"
    if ECHO: model_name += "ECHO_"
    if RH: model_name += "RH_"
    model_name += f"{init_fm}_{lr}_{loss_fc}"
    print(f"Training model {model_name}")
    initialize_wandb(lr=lr, init_fm=init_fm, loss_fc=loss_fc, run_name=model_name, small_test=small_test)

    batch_size = params["batch_size"]
    train_loader, val_loader, train_ds, val_ds = make_dataloader(CAM, ECHO, RH, batch_size, num_workers=0,
                                                                 small_test=small_test)
    dataset_time = time.time() - start_time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(1, 1, init_fm)
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)

    post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
    if loss_fc == "DL":
        loss_fn = monai.losses.DiceLoss(sigmoid=True)
    elif loss_fc == "BCE":
        loss_fn = torch.nn.BCEWithLogitsLoss()
    else:
        loss_fn = monai.losses.DiceCELoss(sigmoid=True, lambda_dice=0.5, lambda_ce=0.5)

    model_folder = os.path.join(out_path, 'model')
    model_path = os.path.join(model_folder, f'{model_name}.pth')
    if not os.path.exists(model_folder):
        print(f'Making {model_folder} folder')
        os.makedirs(model_folder)

    temp_folder = os.path.join(out_path, 'temp')
    temp_model_path = os.path.join(temp_folder, f'temp_{model_name}.pth')
    if not os.path.exists(temp_folder):
        print(f'Making {temp_folder} folder')
        os.makedirs(temp_folder)

    run_path = os.path.join(out_path, 'runs', model_name)
    if not os.path.exists(run_path):
        print(f'Making {run_path} folder')
        os.makedirs(run_path)

    # ------------------------------ Starting training ------------------------------
    best_metric = -1
    best_metric_epoch = -1
    epoch_loss_values = list()
    metric_values = list()
    epoch_time = list()
    train_time = list()
    val_time = list()
    other_init_time = time.time()

    print(f'\n\nStarting training:')
    training_epochs = params["training_epochs"]
    if small_test: training_epochs = 10
    for epoch in range(training_epochs):
        epoch_start = time.time()
        print("-" * training_epochs)
        print(f"epoch {epoch + 1}/{training_epochs}")
        model.train()
        epoch_loss = 0
        step = 0
        for batch_data in train_loader:
            step += 1
            inputs = batch_data["img"].to(device)
            labels = batch_data["gt"].to(device)

            """plt.imshow(inputs[0].cpu().numpy().squeeze(), cmap="gray")
            plt.show()
            plt.close()"""

            optimizer.zero_grad()
            outputs = model(inputs)  # Model prediction

            loss = loss_fn(outputs, labels)

            loss.backward()
            optimizer.step()

            # Clear cached memory after each batch
            torch.cuda.empty_cache()

            epoch_loss += loss.item()
            epoch_len = len(train_ds) // train_loader.batch_size
            # print(f"{step}/{epoch_len}, train_loss: {loss.item():.4f}")
            wandb.log({'train loss': loss.item()})
        epoch_loss /= step
        epoch_loss_values.append(epoch_loss)
        print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
        wandb.log({'average train loss': epoch_loss, 'epoch': epoch})
        train_time.append(time.time() - epoch_start)

        # ------------------------------ Starting Validation ------------------------------
        if (epoch + 1) % params["val_interval"] == 0:
            val_start = time.time()
            model.eval()
            with torch.no_grad():
                for val_data in val_loader:
                    val_images, val_labels = val_data["img"].to(device), val_data["gt"].to(device)
                    val_outputs = model(val_images)

                    # Debugging Outputs
                    val_outputs_trans = [post_trans(i) for i in decollate_batch(val_outputs)]
                    val_outputs_np = torch.stack(val_outputs_trans)  # Convert list to tensor
                    dice_metric(y_pred=val_outputs_trans, y=val_labels)

                    # Aggregate the final mean dice result
                metric = dice_metric.aggregate().item()
                print(f'Calculated dice metric: {metric:.4f}')

                # reset the status for next validation round
                dice_metric.reset()
                metric_values.append(metric)

                # Clear cached memory after validation
                torch.cuda.empty_cache()

                wandb.log({'val dice': np.mean(metric), 'epoch': epoch})
                if metric > best_metric:
                    best_metric = metric
                    best_metric_epoch = epoch + 1
                    torch.save(
                        {'model_state_dict': model.state_dict(), 'best_dice': metric, 'best_epoch': best_metric_epoch},
                        model_path)
                    plot_overlay(val_images, val_labels, val_outputs_np, epoch, tag="best_prediction_overlay", index=0)
                    print("saved new best metric model")
                print("current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(epoch + 1,
                                                                                                              metric,
                                                                                                              best_metric,
                                                                                                              best_metric_epoch))
                # plot the last model output as GIF image in weights and biases with the corresponding image and label
                # log_2d_or_3d_image_to_wandb(val_images, epoch + 1, tag="image", index=0)
                # log_2d_or_3d_image_to_wandb(val_labels, epoch + 1, tag="ground truth", index=0)
                # log_2d_or_3d_image_to_wandb(val_outputs, epoch + 1, tag="prediction", index=0)
            val_time.append(time.time() - val_start)

        if (epoch + 1) % params["temp_save"] == 0:
            torch.save(
                {'model_state_dict': model.state_dict(), 'last_epoch': epoch, 'optimizer': optimizer.state_dict()},
                temp_model_path)
            # plot_overlay(val_images, val_labels, val_outputs_np, epoch + 1, tag="prediction_overlay", index=0)
            # Early end test: when there has been params["es_epoch"] epochs since last best, will break run
        if (epoch - best_metric_epoch >= params["es_epoch"]):
            print(f'No change in {params["es_epoch"]} epochs, stopping early')
            break
        epoch_time.append(time.time() - epoch_start)
    print(f"train completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}")
    wandb.finish()
    total_time = time.time() - start_time
    print(" Done training with saved frames")

    values = (
        "\n--- Overall Statistics ---\n"
        f"Dataset and loader initialization = {dataset_time:.4f} seconds\n"
        f"Other initialization = {other_init_time - start_time:.4f} seconds\n"
        f"Average train time = {np.mean(train_time):.4f} seconds\n"
        f"Average val time = {np.mean(val_time):.4f} seconds\n"
        f"Average epoch time = {np.mean(epoch_time):.4f} frames/second\n"
        f"Total time = {total_time:.2f} seconds\n"
        f"Saved at epoch {best_metric_epoch}"
    )

    print(values)

    # Save statistics to a text file
    if not os.path.exists(os.path.join(out_path, "inference_statistics")):
        print(f'Making {os.path.join(out_path, "inference_statistics")} folder')
        os.makedirs(os.path.join(out_path, "inference_statistics"))
    with open(os.path.join(out_path, "inference_statistics", f"{model_name}.txt"), "w") as stats_file:
        stats_file.write(values)


def train_model_que(params, init_fm, loss_fc, dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test):
    '''
    :param init_fm: Initial size of feature map for U-Net model
    :param lr: Learning rate during training

    :param loss_fc: Loss function during training
    :param CAM: Boolean for using camus dataset
    :param ECHO: Boolean for using echonet-dynamics dataset
    :param RH: Boolean for using RH-LV dataset
    '''
    start_time = time.time()
    # Creating model name
    model_name = ""
    lr = params["lr"]
    if lr == 1e-4:
        lr_str = "1e-4"
    else:
        lr_str = lr
    model_name += f"{dataset_name}{init_fm}_{lr_str}_{loss_fc}"
    print(f"Training model {model_name}")
    initialize_wandb(lr=lr, init_fm=init_fm, loss_fc=loss_fc, run_name=model_name, small_test=small_test)

    batch_size = params["batch_size"]
    dataset_time = time.time() - start_time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(1, 1, init_fm)
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)

    post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
    if loss_fc == "DL":
        loss_fn = monai.losses.DiceLoss(sigmoid=True)
    elif loss_fc == "BCE":
        loss_fn = torch.nn.BCEWithLogitsLoss()
    else:
        loss_fn = monai.losses.DiceCELoss(sigmoid=True, lambda_dice=0.5, lambda_ce=0.5)

    model_folder = os.path.join(out_path, 'model')
    model_path = os.path.join(model_folder, f'{model_name}.pth')
    if not os.path.exists(model_folder):
        print(f'Making {model_folder} folder')
        os.makedirs(model_folder)

    temp_folder = os.path.join(out_path, 'temp')
    temp_model_path = os.path.join(temp_folder, f'temp_{model_name}.pth')
    if not os.path.exists(temp_folder):
        print(f'Making {temp_folder} folder')
        os.makedirs(temp_folder)

    run_path = os.path.join(out_path, 'runs', model_name)
    if not os.path.exists(run_path):
        print(f'Making {run_path} folder')
        os.makedirs(run_path)

    # ------------------------------ Starting training ------------------------------
    best_metric = -1
    best_metric_epoch = -1
    epoch_loss_values = list()
    metric_values = list()
    epoch_time = list()
    train_time = list()
    val_time = list()
    other_init_time = time.time()

    print(f'\n\nStarting training:')
    training_epochs = params["training_epochs"]
    if small_test: training_epochs = 10
    for epoch in range(training_epochs):
        epoch_start = time.time()
        print("-" * training_epochs)
        print(f"epoch {epoch + 1}/{training_epochs}")
        model.train()
        epoch_loss = 0
        step = 0
        for batch_data in train_loader:
            step += 1
            inputs = batch_data["img"].to(device)
            labels = batch_data["gt"].to(device)

            """plt.imshow(inputs[0].cpu().numpy().squeeze(), cmap="gray")
            plt.show()
            plt.close()"""

            optimizer.zero_grad()
            outputs = model(inputs)  # Model prediction

            loss = loss_fn(outputs, labels)

            loss.backward()
            optimizer.step()

            # Clear cached memory after each batch
            torch.cuda.empty_cache()

            epoch_loss += loss.item()
            epoch_len = len(train_ds) // train_loader.batch_size
            # print(f"{step}/{epoch_len}, train_loss: {loss.item():.4f}")
            wandb.log({'train loss': loss.item()})
        epoch_loss /= step
        epoch_loss_values.append(epoch_loss)
        print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
        wandb.log({'average train loss': epoch_loss, 'epoch': epoch})
        train_time.append(time.time() - epoch_start)

        # ------------------------------ Starting Validation ------------------------------
        if (epoch + 1) % params["val_interval"] == 0:
            val_start = time.time()
            model.eval()
            with torch.no_grad():

                for val_data in val_loader:
                    val_images, val_labels = val_data["img"].to(device), val_data["gt"].to(device)
                    val_outputs = model(val_images)

                    # Debugging Outputs
                    val_outputs_trans = [post_trans(i) for i in decollate_batch(val_outputs)]
                    val_outputs_np = torch.stack(val_outputs_trans)  # Convert list to tensor
                    dice_metric(y_pred=val_outputs_trans, y=val_labels)

                    # Aggregate the final mean dice result
                metric = dice_metric.aggregate().item()
                print(f'Calculated dice metric: {metric:.4f}')

                # reset the status for next validation round
                dice_metric.reset()
                metric_values.append(metric)

                # Clear cached memory after validation
                torch.cuda.empty_cache()

                wandb.log({'val dice': np.mean(metric), 'epoch': epoch})
                if metric > best_metric:
                    best_metric = metric
                    best_metric_epoch = epoch + 1
                    torch.save(
                        {'model_state_dict': model.state_dict(), 'best_dice': metric, 'best_epoch': best_metric_epoch},
                        model_path)
                    plot_overlay(val_images, val_labels, val_outputs_np, epoch, tag="best_prediction_overlay", index=0)
                    print("saved new best metric model")
                print("current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(epoch + 1,
                                                                                                              metric,
                                                                                                              best_metric,
                                                                                                              best_metric_epoch))
                # plot the last model output as GIF image in weights and biases with the corresponding image and label
                # log_2d_or_3d_image_to_wandb(val_images, epoch + 1, tag="image", index=0)
                # log_2d_or_3d_image_to_wandb(val_labels, epoch + 1, tag="ground truth", index=0)
                # log_2d_or_3d_image_to_wandb(val_outputs, epoch + 1, tag="prediction", index=0)
            val_time.append(time.time() - val_start)

        if (epoch + 1) % params["temp_save"] == 0:
            torch.save(
                {'model_state_dict': model.state_dict(), 'last_epoch': epoch, 'optimizer': optimizer.state_dict()},
                temp_model_path)
            # plot_overlay(val_images, val_labels, val_outputs_np, epoch + 1, tag="prediction_overlay", index=0)
            # Early end test: when there has been params["es_epoch"] epochs since last best, will break run
        if (epoch - best_metric_epoch >= params["es_epoch"]):
            print(f'No change in {params["es_epoch"]} epochs, stopping early')
            break
        epoch_time.append(time.time() - epoch_start)
    print(f"train completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}")
    wandb.finish()
    total_time = time.time() - start_time
    print(" Done training with saved frames")

    values = (
        "\n--- Overall Statistics ---\n"
        f"Dataset and loader initialization = {dataset_time:.4f} seconds\n"
        f"Other initialization = {other_init_time - start_time:.4f} seconds\n"
        f"Average train time = {np.mean(train_time):.4f} seconds\n"
        f"Average val time = {np.mean(val_time):.4f} seconds\n"
        f"Average epoch time = {np.mean(epoch_time):.4f} frames/second\n"
        f"Total time = {total_time:.2f} seconds\n"
        f"Saved at epoch {best_metric_epoch}"
    )

    print(values)

    # Save statistics to a text file
    if not os.path.exists(os.path.join(out_path, "inference_statistics")):
        print(f'Making {os.path.join(out_path, "inference_statistics")} folder')
        os.makedirs(os.path.join(out_path, "inference_statistics"))
    with open(os.path.join(out_path, "inference_statistics", f"{model_name}.txt"), "w") as stats_file:
        stats_file.write(values)



def rot_test():
    train_loader, val_loader, train_ds, val_ds = make_dataloader(True, True, True, batch_size=5, num_workers=0,
                                                                 small_test=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Assuming you already created train_loader
    for batch_data in train_loader:
        images = batch_data["img"].to(device)
        labels = batch_data["gt"].to(device)

        batch_size = images.shape[0]
        for i in range(batch_size):
            print("inside for loop")
            img_np = images[i].cpu().numpy().squeeze()
            label_np = labels[i].cpu().numpy().squeeze()

            fig, ax = plt.subplots(1, 2, figsize=(8, 4))
            ax[0].imshow(img_np, cmap="gray")
            ax[0].set_title("Transformed Image")
            ax[1].imshow(img_np, cmap="gray")
            ax[1].imshow(label_np, cmap="rainbow", alpha=0.4)
            ax[1].set_title("Transformed Label")
            plt.show()
        exit()


'''
new: 75% - 15% - 10%
    Camus values: 2000
        num train files : 1500
        num val files : 300
        num test files : 200
    EchoNet values: 14870 + 2576 = 17446
        num train files : 13085
        num val files : 2617
        num test files : 1744
    RH values: 9741
        train files : 7305
        num val files : 1461
        num test files : 975


old EchoNet values: 8192 + 2576 = 10768
        num train files : 8076
        num val files : 1615
        num test files : 1077

old: 75% - 5% - 20%
    Camus values:
        num train files : 1500
        num val files : 100
        num test files : 400
    EchoNet values:
        num train files : 7465
        num val files : 1288
        num test files : 1277
    RH values:
        train files : 7305
        num val files : 448
        num test files : 9741 - 7793 = 1948
'''
if __name__ == '__main__':
    params = {
        "temp_save": 5,
        "training_epochs": 150,  # 3,#30,#
        "val_interval": 1,
        "es_epoch": 20,
        "es_diff": 1e-2,
        "lr": 1e-4,  # 1e-5
        "batch_size": 32

    }

    out_path = 'test_training3DS/new_EchoNet'#test_training3DS/wandb'  #'test_training3DS/small_test'#
    # train_model(params, 8, 1e-5, "DL", True, False, True, out_path, small_test=False)

    CAM = True
    ECHO = True
    RH = True
    dataset_name = ""
    if CAM: dataset_name += "CAM_"
    if ECHO: dataset_name += "ECHO_"
    if RH: dataset_name += "RH_"
    train_loader, val_loader, train_ds, val_ds = make_dataloader(CAM=CAM, ECHO=ECHO, RH=RH,
                                                                 batch_size=params["batch_size"], num_workers=0,
                                                                 small_test=False)

    train_model_que(params, 16, "BCE", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)
    train_model_que(params, 16, "DL", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)
    train_model_que(params, 16, "BOTH", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)

    CAM = True
    ECHO = True
    RH = False
    dataset_name = ""
    if CAM: dataset_name += "CAM_"
    if ECHO: dataset_name += "ECHO_"
    if RH: dataset_name += "RH_"
    train_loader, val_loader, train_ds, val_ds = make_dataloader(CAM=CAM, ECHO=ECHO, RH=RH,
                                                                 batch_size=params["batch_size"], num_workers=0,
                                                                 small_test=False)

    train_model_que(params, 8, "BCE", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)
    train_model_que(params, 8, "DL", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)
    train_model_que(params, 8, "BOTH", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)
    train_model_que(params, 16, "BCE", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)
    train_model_que(params, 16, "DL", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)
    train_model_que(params, 16, "BOTH", dataset_name, out_path, train_loader, val_loader, train_ds, val_ds,
                    small_test=False)