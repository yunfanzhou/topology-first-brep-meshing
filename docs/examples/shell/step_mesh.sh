# Meshes the model converted from a STEP file (data/step/00004286.hdf5): both stages, the topology
# check and the measurements, as docs/tutorials/step-to-mesh.md shows.

# --8<-- [start:forward]
python main.py data/step/00004286.hdf5 out/00004286 --error_rel 0.001
# --8<-- [end:forward]

# --8<-- [start:remesh]
python remeshing/remesh.py out/00004286 --len_rel 0.05
# --8<-- [end:remesh]

# --8<-- [start:check]
python check_topology.py data/step/00004286.hdf5 out/00004286
# --8<-- [end:check]

# --8<-- [start:measure]
python get_distance.py -i out/00004286 --cad-root data/step/00004286.hdf5 \
    -o out/00004286/distance.csv
python get_metrics.py -i out/00004286 -o out/00004286/metrics.csv
# --8<-- [end:measure]

# --8<-- [start:summary]
cat out/00004286/distance.csv out/00004286/metrics_counts.csv
python - out/00004286/metrics.csv <<'PY'
import sys
import numpy as np

m = np.genfromtxt(sys.argv[1], delimiter=",", names=True,
                  dtype=None, encoding=None)  # mesh_id, min_angle, radius_ratio
angle, ratio = m["min_angle"], m["radius_ratio"]
print(len(angle), "triangles")
print(f"smallest angle: min {angle.min():.2f}, mean {angle.mean():.1f} degrees")
print(f"under 5 degrees: {np.sum(angle < 5)}; under 20 degrees: {np.mean(angle < 20) * 100:.1f}%")
print(f"radius ratio: min {ratio.min():.4f}, mean {ratio.mean():.3f}")
PY
# --8<-- [end:summary]
