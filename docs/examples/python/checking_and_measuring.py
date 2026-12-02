# tutorials/checking-and-measuring.md: one line per model from the CSV files of get_distance.py and
# get_metrics.py.
# docs-example: needs shell/checking_and_measuring.sh
import csv
from collections import defaultdict

import numpy as np

# --8<-- [start:summary]
with open("out/simple_distance.csv") as f:
    hausdorff = {row["mesh_id"]: float(row["hausdorff"]) for row in csv.DictReader(f)}
with open("out/simple_metrics_counts.csv") as f:
    counts = {row["mesh_id"]: row for row in csv.DictReader(f)}
min_angle = defaultdict(list)
with open("out/simple_metrics.csv") as f:
    for row in csv.DictReader(f):
        min_angle[row["mesh_id"]].append(float(row["min_angle"]))

for model in sorted(counts):
    a = np.array(min_angle[model])
    print(f"{model}: {counts[model]['num_faces']} triangles, Hausdorff {hausdorff[model]:.5f}, "
          f"smallest angle {a.min():.1f}, median {np.median(a):.1f}, under 30 degrees {100 * np.mean(a < 30):.1f}%")
# --8<-- [end:summary]
