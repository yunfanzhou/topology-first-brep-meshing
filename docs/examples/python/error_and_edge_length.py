# tutorials/error-and-edge-length.md: a table of the runs of shell/error_and_edge_length.sh, from their outputs
# and the CSV files of get_distance.py and get_metrics.py.
# docs-example: needs shell/error_and_edge_length.sh
import csv
import pickle
from collections import defaultdict

import meshio

# --8<-- [start:table]
for d in ["error_rel", "len_rel"]:
    with open(f"out/{d}_distance.csv") as f:
        hausdorff = {row["mesh_id"]: float(row["hausdorff"]) for row in csv.DictReader(f)}
    angles = defaultdict(list)  # smallest angle of each triangle, by run
    with open(f"out/{d}_metrics.csv") as f:
        for row in csv.DictReader(f):
            angles[row["mesh_id"]].append(float(row["min_angle"]))

    print(f"--{d} | forward triangles | remeshed triangles | Hausdorff | smallest angle | under 30 degrees")
    for value in sorted(hausdorff, key=float, reverse=True):
        with open(f"out/{d}/{value}/fused.pkl", "rb") as f:
            forward = len(pickle.load(f)[1])
        remeshed = len(meshio.read(f"out/{d}/{value}/remeshed.vtu").cells_dict["triangle"])
        a = angles[value]
        under_30 = 100 * sum(x < 30 for x in a) / len(a)
        print(f"{value} | {forward} | {remeshed} | {hausdorff[value]:.5f} | {min(a):.2f} | {under_30:.1f}%")
    print()
# --8<-- [end:table]
