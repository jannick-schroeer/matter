from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement

sim = "collapse"
source = Path(f"./{sim}")
destination = Path(f"./{sim}_paraview")
destination.mkdir(parents=True, exist_ok=True)

for path in sorted(source.glob("particles_f*.ply")):
    ply = PlyData.read(path)
    vertices = ply["vertex"].data

    dtype = list(vertices.dtype.descr) + [("z", vertices["x"].dtype)]
    converted = np.empty(vertices.shape, dtype=dtype)

    for name in vertices.dtype.names:
        converted[name] = vertices[name]
    converted["z"] = 0

    result = PlyData(
        [PlyElement.describe(converted, "vertex")],
        text=False,
        byte_order="<",
    )
    result.write(destination / path.name)

print(f"Converted frames are in {destination}")