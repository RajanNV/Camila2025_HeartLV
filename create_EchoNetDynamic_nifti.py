"""
This program looks at the EchoNet-Dynamics datasets avi files and creates the ground truth annotations
the CSV files describes, saving both the creates annotation and corresponding frame in a decided folder.
"""

import numpy as np
import os
import pandas as pd
import skimage.draw
import nibabel as nib
from create_EchoNetDynamic_nifti_utils import loadvideo, extract_frames
import cv2


def save_new_gt(save_dir, data, root):
    """The main function that goes through all training or validation data and call son functions to both
    create and save the ground truth annotation and its corresponding frame
    """
    fnames = data["FileName"].tolist()
    fnames = [fn + ".avi" for fn in fnames if os.path.splitext(fn)[1] == ""]  # Assume avi if no suffix
    idx = 0
    for video_filename in fnames:
        idx += 1
        video_path = os.path.join(root, 'Videos', video_filename)
        csv_volum_file = os.path.join(root, 'VolumeTracings.csv')
        csv_filelist_file = os.path.join(root, 'FileList.csv')

        fileList = pd.read_csv(csv_filelist_file)
        file_data = fileList[fileList['FileName'] == video_filename.replace('.avi', '')]
        fps = file_data['FPS']
        video_dimensions = (int(file_data['FrameWidth']), int(file_data['FrameHeight']))  # (112,112)

        # Generate masks for the specified frames
        masks, frame_numbers = generate_ground_truth_masks_from_csv(csv_volum_file, video_filename, video_dimensions)
        frames = extract_frames(video_path, frame_rate=int(fps), frame_interval=0)

        if len(frame_numbers) > 0:
            affine = np.eye(4)
            # Assuming we want to align the masks with the frame orientation
            save_as_nifti(np.mean(frames[frame_numbers[0]], axis=2), video_filename, 'EDV', save_dir, affine)
            save_as_nifti(masks[frame_numbers[0]], video_filename, 'EDV_gt', save_dir, affine)
            save_as_nifti(np.mean(frames[frame_numbers[1]], axis=2), video_filename, 'ESV', save_dir, affine)
            save_as_nifti(masks[frame_numbers[1]], video_filename, 'ESV_gt', save_dir, affine)
        else:
            print(f'{video_filename} does not have any gt in cvs file,\n  num frames with gt was {len(frame_numbers)}')
        print(f'{idx}/{len(fnames)} done')

def save_as_nifti(array, avi_path, f_type, save_dir, affine=None):
    '''
    Saves an array as a NIfTI image with a specified affine transformation.
    :param array: The data array to save
    :param avi_path: Path to the AVI video (used for naming the file)
    :param f_type: Frame type (e.g., EDV, ESV)
    :param save_dir: Directory to save the output NIfTI file
    :param affine: The affine matrix for the frame
    '''
    frame_name = os.path.basename(avi_path).replace('.avi', f'_{f_type}.nii.gz')
    frame_path = os.path.join(save_dir, frame_name)
    nifti_image = nib.Nifti1Image(array, affine)
    nib.save(nifti_image, frame_path)

def create_mask_from_segments(segments, width, height):
    """Create a filled binary mask from multiple line segments by reconstructing the contour."""
    # Extract endpoints from segments
    x1 = np.array([s[0] for s in segments])
    y1 = np.array([s[1] for s in segments])
    x2 = np.array([s[2] for s in segments])
    y2 = np.array([s[3] for s in segments])

    # Combine points to form a closed polygon
    x = np.concatenate([x1, x2[::-1]])
    y = np.concatenate([y1, y2[::-1]])

    # Create polygon mask
    rr, cc = skimage.draw.polygon(np.rint(y).astype(int), np.rint(x).astype(int), (height, width))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[rr, cc] = 1
    return mask

def generate_ground_truth_masks_from_csv(csv_volum_file, video_filename, video_dimensions):
    """ Generate ground truth masks for a given video based on CSV data """
    # Load CSV
    data = pd.read_csv(csv_volum_file)

    # Filter the data for the specific video file
    video_data = data[data['FileName'] == video_filename]
    frame_numbers = np.unique(np.array(video_data['Frame']))
    width, height = video_dimensions
    masks = {}

    for frame_number in frame_numbers:
        # Get the line segments for the specific frame
        frame_data = video_data[video_data['Frame'] == frame_number]

        segments = []
        for _, row in frame_data.iterrows():
            x1, y1, x2, y2 = row['X1'], row['Y1'], row['X2'], row['Y2']
            segments.append((x1, y1, x2, y2))

        # Create the mask for the frame
        mask = create_mask_from_segments(segments, width, height)
        masks[frame_number] = mask

    return masks, frame_numbers



def create_mask_from_segments_no_interpolation(segments, width, height):
    """ Create a binary mask from multiple line segments for a single frame
        There is no filling of the space between the different rectangles so the segmentation looks like a skeletal structure of the LV.
        Not being used anymore.
    """
    mask = np.zeros((height, width), dtype=np.uint8)

    for segment in segments:
        # Extract coordinates from each segment
        x1, y1, x2, y2 = segment
        # Draw the line segment on the mask
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, thickness=1)
    return mask
"""
#old code:

# Function to ensure lists within a defaultdict
def defaultdict_of_lists():
    return collections.defaultdict(list)
    
def save_files(root, save_dir, data):
    header = data.columns.tolist()
    fnames = data["FileName"].tolist()
    fnames = [fn + ".avi" for fn in fnames if os.path.splitext(fn)[1] == ""]  # Assume avi if no suffix
    outcome = data.values.tolist()

    # Check for missing files
    missing = set(fnames) - set(os.listdir(os.path.join(root, "Videos")))
    if len(missing) != 0:
        print("{} videos could not be found in {}:".format(len(missing), os.path.join(root, "Videos")))
        for f in sorted(missing):
            print("\t", f)
        raise FileNotFoundError(os.path.join(root, "Videos", sorted(missing)[0]))

    # Load traces
    frames = collections.defaultdict(list)
    trace = collections.defaultdict(defaultdict_of_lists)

    with open(os.path.join(root, "VolumeTracings.csv")) as f:
        header = f.readline().strip().split(",")
        assert header == ["FileName", "X1", "Y1", "X2", "Y2", "Frame"]

        for line in f:
            filename, x1, y1, x2, y2, frame = line.strip().split(',')
            x1, y1, x2, y2, frame = float(x1), float(y1), float(x2), float(y2), int(frame)
            if frame not in trace[filename]:
                frames[filename].append(frame)
            trace[filename][frame].append((x1, y1, x2, y2))

    for filename in frames:
        for frame in frames[filename]:
            trace[filename][frame] = np.array(trace[filename][frame])

    # Filter videos with missing traces
    keep = [len(frames[f]) >= 2 for f in fnames]
    fnames = [f for (f, k) in zip(fnames, keep) if k]
    outcome = [f for (f, k) in zip(outcome, keep) if k]
    print(len(fnames))
    exit()

    orb = cv2.ORB_create()
    for index in range(len(fnames)):
        avi_path = os.path.join(root, "Videos", fnames[index])
        video = loadvideo(avi_path).astype(np.float32)

        key = fnames[index]
        edv_idx, esv_idx = frames[key][-1], frames[key][0]

        # Extract and convert RGB frame to grayscale by averaging the color channels
        edv_frame = video[:, edv_idx, :, :]  # Extract EDV frame
        edv_frame = np.mean(edv_frame, axis=0)
        edv_affine = calculate_affine(orb, np.mean(video[:, edv_idx-1, :, :],axis=0), edv_frame)
        affine2 = calculate_affine(orb, np.mean(video[:, edv_idx-2, :, :], axis=0), np.mean(video[:, edv_idx-1, :, :], axis=0))
        affine3 = calculate_affine(orb, np.mean(video[:, edv_idx - 3, :, :], axis=0),
                                   np.mean(video[:, edv_idx - 2, :, :], axis=0))
        print(f'affines: \n{affine3}\n\n{affine2}\n\n{edv_affine}')

        esv_frame = video[:, esv_idx, :, :]  # Extract ESV frame
        esv_frame = np.mean(esv_frame, axis=0)
        esv_affine = calculate_affine(orb, np.mean(video[:, esv_idx-1, :, :],axis=0), esv_frame)

        edv_mask = create_mask_from_trace(trace[key][edv_idx], video.shape[2:])
        esv_mask = create_mask_from_trace(trace[key][esv_idx], video.shape[2:])

        affine = np.eye(4)
        # Assuming we want to align the masks with the frame orientation
        save_as_nifti(edv_frame, avi_path, 'EDV', save_dir, affine)#edv_affine)
        save_as_nifti(edv_mask, avi_path, 'EDV_gt', save_dir, affine)#edv_affine)
        save_as_nifti(esv_frame, avi_path, 'ESV', save_dir, affine)#esv_affine)
        save_as_nifti(esv_mask, avi_path, 'ESV_gt', save_dir, affine)#esv_affine)

    print("Done saving all files!")

def save_test_files(root, save_dir, data, save_num=10):
    header = data.columns.tolist()
    fnames = data["FileName"].tolist()
    fnames = [fn + ".avi" for fn in fnames if os.path.splitext(fn)[1] == ""]  # Assume avi if no suffix
    # Check for missing files
    missing = set(fnames) - set(os.listdir(os.path.join(root, "Videos")))
    if len(missing) != 0:
        print("{} videos could not be found in {}:".format(len(missing), os.path.join(root, "Videos")))
        for f in sorted(missing):
            print("\t", f)
        raise FileNotFoundError(os.path.join(root, "Videos", sorted(missing)[0]))

    orb = cv2.ORB_create()
    for index in range(len(fnames)):
        if index < save_num:
            avi_path = os.path.join(root, "Videos", fnames[index])
            video = loadvideo(avi_path).astype(np.float32)
            print(f'{index}, avi_path: {avi_path}')
            for i in range(1,video.shape[1]):
            # Extract and convert RGB frame to grayscale by averaging the color channels
                frame = video[:, i, :, :]  # Extract EDV frame
                gray_frame = np.mean(frame, axis=0)
                affine = calculate_affine(orb, np.mean(video[:, i - 1, :, :], axis=0), gray_frame)
                # flipp and rotate so its the right way when opening in itk snap
                #flipped_frame = np.rot90(gray_frame, k=3)
                #flipped_frame = np.flipud(flipped_frame)
                #save_as_nifti(flipped_frame, avi_path, f'{i:04}', save_dir, affine)
                save_as_nifti(gray_frame, avi_path, f'{i:04}', save_dir, affine)
    print("Done saving all files!")

def calculate_affine(orb, prev_frame, curr_frame):
    # Convert to uint8 for cv2
    prev_gray = prev_frame.astype(np.uint8)
    curr_gray = curr_frame.astype(np.uint8)

    # Detect keypoints and descriptors
    prev_keypoints, prev_descriptors = orb.detectAndCompute(prev_gray, None)
    curr_keypoints, curr_descriptors = orb.detectAndCompute(curr_gray, None)

    # Match features between frames
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(prev_descriptors, curr_descriptors)
    matches = sorted(matches, key=lambda x: x.distance)

    # Extract matched points
    prev_pts = np.float32([prev_keypoints[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    curr_pts = np.float32([curr_keypoints[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Estimate affine transformation
    matrix, _ = cv2.estimateAffinePartial2D(prev_pts, curr_pts)
    return matrix

def create_mask_from_trace(trace_points, shape):
    '''Creates a binary mask from the tracing points for a specific frame shape.'''
    x1, y1, x2, y2 = trace_points[:, 0], trace_points[:, 1], trace_points[:, 2], trace_points[:, 3]
    x = np.concatenate((x1[1:], np.flip(x2[1:])))
    y = np.concatenate((y1[1:], np.flip(y2[1:])))
    r, c = skimage.draw.polygon(np.rint(y).astype(int), np.rint(x).astype(int), shape)
    mask = np.zeros(shape, np.float32)
    mask[r, c] = 1
    return mask
"""


# Main execution
if __name__ == '__main__':
    root = r"C:\Users\Camil\Desktop\echo_project\Master_writing\EchoNet-Dynamic"
    data = pd.read_csv(os.path.join(root, "FileList.csv"))
    data["Split"] = data["Split"].str.upper()
    train_data = data[data["Split"] == "TRAIN"]
    val_data = data[data["Split"] == "VAL"]
    test_data = data[data["Split"] == "TEST"]
    print(f'all data = {len(train_data) + len(val_data) + len(test_data)}\n  train data = {len(train_data)}, val data = {len(val_data)}, test data = {len(test_data)}')

    train_save_dir = os.path.join('EchoNet_saved_frames','train')
    val_save_dir = os.path.join('EchoNet_saved_frames', 'val')

    #save_new_gt(train_save_dir, train_data, root)
    save_new_gt(val_save_dir, val_data, root)