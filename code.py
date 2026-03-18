import SimpleITK as sitk
import numpy as np
import cv2
import nibabel as nib
from skimage.segmentation import chan_vese
from scipy.ndimage import label, binary_fill_holes

# --------------------------------
# Load cropped NRRD
# --------------------------------
input_file = "131892 AXIAL cropped.nrrd"
img_sitk = sitk.ReadImage(input_file)
img = sitk.GetArrayFromImage(img_sitk).astype(np.float32)

print("Loaded:", input_file, "| Shape:", img.shape)

# Output mask
# 0 = background
# 1 = tooth
# 2 = pulp
final_mask = np.zeros_like(img, dtype=np.uint8)

# --------------------------------
# Process ALL slices
# --------------------------------
for i in range(img.shape[0]):

    slice_img = img[i]

    # Skip empty slices
    if np.std(slice_img) < 1:
        continue

    # --------------------------------
    # 1️⃣ TOOTH SEGMENTATION (Strong Boundary)
    # --------------------------------
    norm = cv2.normalize(slice_img, None, 0, 1.0, cv2.NORM_MINMAX)

    cv_mask = chan_vese(
        norm,
        mu=0.25,            # smoother boundary
        lambda1=1,
        lambda2=1,
        tol=1e-3,
        max_num_iter=300,
        dt=0.5,
        init_level_set="checkerboard"
    )

    tooth_mask = cv_mask.astype(np.uint8)

    # Clean tooth mask
    tooth_mask = binary_fill_holes(tooth_mask).astype(np.uint8)
    tooth_mask = cv2.morphologyEx(
        tooth_mask,
        cv2.MORPH_CLOSE,
        np.ones((7,7), np.uint8)
    )

    # Remove tiny regions
    labeled_tooth, num_tooth = label(tooth_mask)
    if num_tooth > 0:
        sizes = [(labeled_tooth == j).sum() for j in range(1, num_tooth+1)]
        biggest = np.argmax(sizes) + 1
        tooth_mask = (labeled_tooth == biggest).astype(np.uint8)

    # Save tooth
    final_mask[i][tooth_mask == 1] = 1

    # If no tooth → skip pulp
    if np.sum(tooth_mask) < 100:
        continue

    # --------------------------------
    # 2️⃣ PULP DETECTION (Only Inside Tooth)
    # --------------------------------
    inside_pixels = slice_img[tooth_mask == 1]

    mean_I = np.mean(inside_pixels)
    std_I  = np.std(inside_pixels)

    # Adaptive pulp threshold
    pulp_thresh = mean_I - (0.70 * std_I)

    pulp_raw = (slice_img < pulp_thresh).astype(np.uint8)

    # IMPORTANT → restrict pulp inside tooth
    pulp_raw = pulp_raw * tooth_mask

    # Clean pulp
    pulp_raw = cv2.medianBlur((pulp_raw * 255).astype(np.uint8), 5)
    pulp_raw = (pulp_raw > 0).astype(np.uint8)

    # Keep largest internal region only
    labeled_pulp, num_pulp = label(pulp_raw)
    if num_pulp > 0:
        sizes = [(labeled_pulp == j).sum() for j in range(1, num_pulp+1)]
        biggest = np.argmax(sizes) + 1
        pulp_final = (labeled_pulp == biggest).astype(np.uint8)
    else:
        pulp_final = np.zeros_like(slice_img)

    # Final safety check
    pulp_final = pulp_final * tooth_mask

    # Save pulp
    final_mask[i][pulp_final == 1] = 2


# --------------------------------
# SAVE OUTPUT
# --------------------------------
sitk_img = sitk.GetImageFromArray(final_mask)
sitk_img.CopyInformation(img_sitk)
sitk.WriteImage(sitk_img, "tooth_and_pulp_final.nrrd")

nib.save(
    nib.Nifti1Image(final_mask.astype(np.uint8), np.eye(4)),
    "tooth_and_pulp_final.nii.gz"
)

print("✅ Saved tooth_and_pulp_final.nrrd and tooth_and_pulp_final.nii.gz")
