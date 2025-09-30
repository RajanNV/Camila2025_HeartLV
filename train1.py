# In current folder run in terminal: tensorboard --logdir=runs
from unet_encoder_decoder import UNet
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import natsort
from torch.utils.tensorboard import SummaryWriter
import monai
from monai.metrics import DiceMetric
from monai.data import create_test_image_2d, list_data_collate, decollate_batch, DataLoader
from monai.transforms import (    Activations,    EnsureChannelFirstd,    AsDiscrete,    Compose,    LoadImaged,
    ScaleIntensityd,    Resized,    RandCoarseDropoutd,    RandRotated,    RandAffined,
    RandFlipd,    RandScaleCropd,    RandBiasFieldd,    RandGaussianNoised, Rotate90d,   RandGaussianSmoothd,
    RandZoomd,    RandAdjustContrastd,    Rand2DElasticd,    ToTensord,)
from monai.visualize import plot_2d_or_3d_image
from glob import glob
import time


def make_dataloader(CAM=True, ECHO=True, RH=True, batch_size=32, num_workers=4, small_test=False):
    if ECHO:
        echo_path = 'EchoNet'
        echo_img = natsort.natsorted(glob(os.path.join(echo_path, 'IMA', '*.nii.gz')))
        echo_gt = natsort.natsorted(glob(os.path.join(echo_path, 'GT', '*.nii.gz')))
        echo_train_set = [{"img": img, "gt": gt} for img, gt in zip(echo_img[:13122], echo_gt[:13122])]
        echo_val_set = [{"img": img, "gt": gt} for img, gt in zip(echo_img[13122:15746], echo_gt[13122:15746])]
    else:
        echo_train_set, echo_val_set = [], []

    if CAM:
        camus_images = natsort.natsorted(glob(os.path.join('CAMUS', "IMA", '*.nii.gz')))
        camus_gt = natsort.natsorted(glob(os.path.join('CAMUS', "GT", '*.nii.gz')))
        camus_train_set = [{"img": img, "gt": gt} for img, gt in zip(camus_images[:1500], camus_gt[:1500])]
        camus_val_set = [{"img": img, "gt": gt} for img, gt in zip(camus_images[1500:1800], camus_gt[1500:1800])]
    else:
        camus_train_set, camus_val_set = [], []

    if RH:
        RH_path = 'RH'
        RH_img = natsort.natsorted(glob(os.path.join(RH_path, "IMA", '*.nii.gz')))
        RH_gt = natsort.natsorted(glob(os.path.join(RH_path, "GT", '*.nii.gz')))
        RH_train_set = [{"img": img, "gt": gt} for img, gt in zip(RH_img[:7305], RH_gt[:7305])]
        RH_val_set = [{"img": img, "gt": gt} for img, gt in zip(RH_img[7305:8766], RH_gt[7305:8766])]
    else:
        RH_train_set, RH_val_set = [], []

    # Interleave train and validation datasets
    train_set = []
    val_set = []

    train_set.extend(camus_train_set)
    train_set.extend(echo_train_set)
    train_set.extend(RH_train_set)

    val_set.extend(camus_val_set)
    val_set.extend(echo_val_set)
    val_set.extend(RH_val_set)

    print(len(train_set), len(val_set))


    # Define transforms for image and segmentation
    train_transforms = Compose(
        [LoadImaged(keys=["img", "gt"]),
         EnsureChannelFirstd(keys=["img", "gt"]),
         Resized(keys=["img"], spatial_size=(256, 256), mode='linear'),
         Resized(keys=["gt"], spatial_size=(256, 256), mode='nearest'),
         RandGaussianNoised(keys=["img"], mean=0.0, std=0.1, prob=0.5),
         RandRotated(keys=["img", "gt"], range_x=4.0, prob=0.5, mode=("bilinear", "nearest")),
         # Rotate90d(keys=["img", "gt"], spatial_axes=(0,1), prob=0.5),
         RandFlipd(keys=["img", "gt"], spatial_axis=0, prob=0.5),
         RandBiasFieldd(keys=["img"], degree=3, coeff_range=(0.0, 0.1), prob=0.5),
         RandAdjustContrastd(keys=["img"], prob=0.5),
         Rand2DElasticd(keys=["img", "gt"], spacing=(20, 20), magnitude_range=(0, 1), prob=0.5,
                        rotate_range=(-0.5, 0.5), mode=("bilinear", "nearest"), ),
         ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0)])


    val_transforms = Compose(
        [LoadImaged(keys=["img", "gt"]),
         EnsureChannelFirstd(keys=["img", "gt"]),
         Resized(keys=["img"], spatial_size=(256, 256), mode='linear'),
         Resized(keys=["gt"], spatial_size=(256, 256), mode='nearest'),
         ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0)])

    # Create a training data loader
    train_ds = monai.data.CacheDataset(data=train_set, transform=train_transforms, num_workers=4)
    # train_ds = monai.data.Dataset(data=train_set, transform=train_transforms)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, collate_fn=list_data_collate,   pin_memory=True, )

    # val_ds = monai.data.Dataset(data=val_set, transform=val_transforms)
    val_ds = monai.data.CacheDataset(data=val_set, transform=val_transforms, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=4, collate_fn=list_data_collate, pin_memory=True)


    return train_loader, val_loader, train_ds, val_ds



def train_model(params, init_fm, lr, loss_fc, CAM, ECHO, RH, out_path, small_test=False):
    start_time = time.time()
    model_name = ""
    if CAM: model_name += "CAM_"
    if ECHO: model_name += "ECHO_"
    if RH: model_name += "RH_"
    model_name += f"{init_fm}_{lr}_{loss_fc}"
    print(f"Training model {model_name}")

    batch_size = params["batch_size"]
    train_loader, val_loader, train_ds, val_ds = make_dataloader(CAM, ECHO, RH,batch_size, small_test)
    dataset_time = time.time() - start_time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(1,1,init_fm)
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
    writer = SummaryWriter(log_dir=run_path)

    # ------------------------------ Starting training ------------------------------
    scaler = torch.cuda.amp.GradScaler()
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

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # loss.backward()
            # optimizer.step()
            epoch_loss += loss.item()
            epoch_len = len(train_ds) // train_loader.batch_size
            # print(f"{step}/{epoch_len}, train_loss: {loss.item():.4f}")
            writer.add_scalar("train_loss", loss.item(), epoch_len * epoch + step)
            writer.flush()  # Flush after every loss scalar logging
        epoch_loss /= step
        epoch_loss_values.append(epoch_loss)
        print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
        writer.add_scalar("average_train_loss", epoch_loss, epoch)
        writer.flush()  # Flush after adding average loss for each epoch
        train_time.append(time.time() - epoch_start)

        # ------------------------------ Starting Validation ------------------------------
        if (epoch + 1) % params["val_interval"] == 0:
            val_start = time.time()
            model.eval()
            with torch.no_grad():
                for val_data in val_loader:
                    val_images, val_labels = val_data["img"].to(device), val_data["gt"].to(device)
                    with torch.cuda.amp.autocast():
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
                writer.add_scalar("val_dice", np.mean(metric), epoch)
                writer.flush()  # Flush after validation dice score
                if metric > best_metric:
                    best_metric = metric
                    best_metric_epoch = epoch + 1
                    torch.save(
                        {'model_state_dict': model.state_dict(), 'best_dice': metric, 'best_epoch': best_metric_epoch},
                        model_path)
                    print("saved new best metric model")
                print("current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(epoch + 1,
                                                                                                              metric,
                                                                                                              best_metric,
                                                                                                              best_metric_epoch))

            val_time.append(time.time() - val_start)

        if (epoch + 1) % params["temp_save"] == 0:
            torch.save(
                {'model_state_dict': model.state_dict(), 'last_epoch': epoch, 'optimizer': optimizer.state_dict()},
                temp_model_path)
            # Early end test: when there has been params["es_epoch"] epochs since last best, will break run
        if (epoch - best_metric_epoch >= params["es_epoch"]):
            print(f'No change in {params["es_epoch"]} epochs, stopping early')
            break
        epoch_time.append(time.time() - epoch_start)
    print(f"train completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}")
    writer.close()
    total_time = time.time() - start_time
    print(" Done training with saved frames")

    values = (   "\n--- Overall Statistics ---\n"
        f"Dataset and loader initialization = {dataset_time:.4f} seconds\n"
        f"Other initialization = {other_init_time - start_time:.4f} seconds\n"
        f"Average train time = {np.mean(train_time):.4f} seconds\n"
        f"Average val time = {np.mean(val_time):.4f} seconds\n"
        f"Average epoch time = {np.mean(epoch_time):.4f} frames/second\n"
        f"Total time = {total_time:.2f} seconds\n"
        f"Saved at epoch {best_metric_epoch}"    )
    print(values)

    # Save statistics to a text file
    if not os.path.exists(os.path.join(out_path,"inference_statistics")):
        print(f'Making {os.path.join(out_path,"inference_statistics")} folder')
        os.makedirs(os.path.join(out_path,"inference_statistics"))
    with open(os.path.join(out_path,"inference_statistics", f"{model_name}.txt"), "w") as stats_file:
        stats_file.write(values)

'''
new: 75% - 15% - 10%
    Camus values: 2000     num train files : 1500      num val files : 300       num test files : 200
    EchoNet values: 14870 + 2576 = 17446        num train files : 13085        num val files : 2617   num test files : 1744
    RH values: 9741          train files : 7305       num val files : 1461        num test files : 975
'''
if __name__ == '__main__':
    params = { "temp_save": 1,    "training_epochs": 500,    "val_interval": 1,  "es_epoch": 20,    "es_diff": 1e-2,
        "lr": 1e-4,  "batch_size": 32  }

    out_path = 'test    '   #rename to folder you want to save model state dicts
    train_model(params, 32, 1e-4, "BCE",   True,True, True, out_path, small_test=False)
