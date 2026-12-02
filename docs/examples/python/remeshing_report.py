# tutorials/remeshing-stage.md: the remeshing reports of shell/remeshing_stage.sh's three runs, and the
# smallest angles of their triangles.
# docs-example: needs shell/remeshing_stage.sh
import json

import meshio
import numpy as np


# --8<-- [start:report]
def smallest_angles(V, F):
    """The smallest angle of each triangle, in degrees."""
    angles = []
    for i in range(3):
        a = V[F[:, (i + 1) % 3]] - V[F[:, i]]
        b = V[F[:, (i + 2) % 3]] - V[F[:, i]]
        cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.min(angles, axis=0)


for run in ["default", "average", "cleanup"]:
    with open(f"out/remesh/{run}/remeshed_report.json") as f:
        report = json.load(f)
    mesh = meshio.read(f"out/remesh/{run}/remeshed.vtu")
    angles = smallest_angles(mesh.points, mesh.cells_dict["triangle"])
    print(f"{run}: {report['#f']} triangles, target length {report['target_length']:.3f}, "
          f"edges {report['min_length']:.3f} to {report['max_length']:.3f} (average {report['avg_length']:.3f}), "
          f"smallest angle {angles.min():.1f}, under 30 degrees {100 * np.mean(angles < 30):.1f}%, "
          f"{report['time_sec']:.2f} s")
# --8<-- [end:report]
