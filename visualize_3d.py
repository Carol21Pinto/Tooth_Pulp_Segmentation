import SimpleITK as sitk
import numpy as np
import pyvista as pv

# ======================================
# LOAD BINARY VOLUME
# ======================================
file_path = "binary_tooth_volume.nrrd"

img = sitk.ReadImage(file_path)
volume = sitk.GetArrayFromImage(img)

print("Binary volume shape:", volume.shape)

# ======================================
# CONVERT TO PYVISTA GRID
# ======================================
volume = np.transpose(volume, (2,1,0))  # (X,Y,Z)

grid = pv.ImageData()
grid.dimensions = np.array(volume.shape) + 1
grid.cell_data["values"] = volume.flatten(order="F")

# ======================================
# EXTRACT TOOTH SURFACE
# ======================================
tooth = grid.threshold(value=1)

# ======================================
# VISUALIZE
# ======================================
plotter = pv.Plotter()
plotter.add_mesh(
    tooth,
    color="yellow",
    opacity=0.7
)

plotter.add_axes()
plotter.show_grid()

plotter.show()