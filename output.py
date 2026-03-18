import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import cv2


# ----------------------------
# LOAD CROPPED CT IMAGE (.nrrd)
# ----------------------------
ct_path = "131892 AXIAL cropped.nrrd"
ct_sitk = sitk.ReadImage(ct_path)
ct = sitk.GetArrayFromImage(ct_sitk)  # shape: [slices, H, W]

print("CT shape:", ct.shape)

# ----------------------------
# LOAD SEGMENTATION MASK (.nrrd)
# ----------------------------
mask_path = "tooth_and_pulp_final.nrrd"
mask_sitk = sitk.ReadImage(mask_path)
mask = sitk.GetArrayFromImage(mask_sitk)  # 0=bg, 1=tooth, 2=pulp

print("Mask shape:", mask.shape)

# ----------------------------
# PICK A SLICE TO VIEW
# ----------------------------
slice_idx = ct.shape[2] // 2  # middle slice
ct_slice = ct[slice_idx]
mask_slice = mask[slice_idx]

# ----------------------------
# CREATE OVERLAY FOR VISUALIZATION
# ----------------------------
# Convert to color image
ct_norm = cv2.normalize(ct_slice, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
ct_rgb = cv2.cvtColor(ct_norm, cv2.COLOR_GRAY2RGB)

overlay = ct_rgb.copy()

# Colors
tooth_color = [255, 255, 0]   # yellow
pulp_color = [0, 255, 0]      # bright green

# Overlay tooth
overlay[mask_slice == 1] = tooth_color

# Overlay pulp
overlay[mask_slice == 2] = pulp_color

# Blend overlay with original
alpha = 0.5
blended = cv2.addWeighted(ct_rgb, 1-alpha, overlay, alpha, 0)

# ----------------------------
# DISPLAY IMAGES
# ----------------------------
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.title("Original Tooth Slice")
plt.imshow(ct_slice, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Segmentation Mask (Labels)")
plt.imshow(mask_slice, cmap="jet")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Overlay (Tooth + Pulp)")
plt.imshow(blended)
plt.axis("off")

plt.show()
