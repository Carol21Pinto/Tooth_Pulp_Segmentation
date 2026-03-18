import SimpleITK as sitk
import numpy as np
import pyvista as pv

# ===============================
# LOAD BINARY VOLUME
# ===============================
file_path = "binary_tooth_volume.nrrd"

img = sitk.ReadImage(file_path)
volume = sitk.GetArrayFromImage(img)

print("Volume shape:", volume.shape)

# Convert orientation
volume = np.transpose(volume, (2,1,0))

# ===============================
# CREATE PYVISTA GRID
# ===============================
grid = pv.ImageData()
grid.dimensions = np.array(volume.shape) + 1
grid.cell_data["values"] = volume.flatten(order="F")

# Extract tooth surface
tooth = grid.threshold(value=1)

# ===============================
# VISUALIZE
# ===============================
plotter = pv.Plotter()
plotter.add_mesh(
    tooth,
    color="yellow",
    opacity=0.8
)

plotter.add_axes()
plotter.show_grid()

plotter.show()