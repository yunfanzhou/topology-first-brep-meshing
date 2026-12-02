# tutorials/checking-and-measuring.md: the distance of get_distance.py face by face, for the two meshes of
# shell/distance_floor.sh, with the number of points of each face's trimming polygons; then the same with
# trimming polygons of 200 points per curve.
# docs-example: needs shell/distance_floor.sh
import igl
import meshio
import numpy as np
from abs import read_parts, sampler

# --8<-- [start:faces]
part = read_parts("data/simple/revolution.hdf5")[0]
faces = part.Solid.faces
bbox = np.asarray(part._geometry_data.bbox)
diag = np.linalg.norm(bbox[0, 1] - bbox[0, 0])
total_area = sum(face.get_area() for face in faces)
meshes = {run: meshio.read(f"out/floor/{run}/remeshed.vtu") for run in ["default", "fine"]}


def sample(faces):
    """The samples of get_distance.py (8,000 and seed 0, its defaults), with the face of each."""
    np.random.seed(0)
    points, face_of_point = [], []
    for face in faces:
        n = int(np.ceil(face.get_area() / total_area * 5 * 8000))
        uv, pt = sampler.random_sample(face, n, min_pts=2)
        inside = face.filter_outside_points(uv)
        points.append(pt[inside])
        face_of_point += [face.id] * int(inside.sum())
    return np.concatenate(points).astype(np.float64), np.array(face_of_point)


def distance(points, mesh):
    """Each point's distance to the mesh, over the bounding box diagonal."""
    sqr_d, _, _ = igl.point_mesh_squared_distance(points, mesh.points.astype(np.float64),
                                                  mesh.cells_dict["triangle"])
    return np.sqrt(np.maximum(sqr_d, 0.0)) / diag


points, face_of_point = sample(faces)
d = {run: distance(points, mesh) for run, mesh in meshes.items()}
print("face | surface | points per trimming curve | default | fine")
for face in faces:
    on_face = face_of_point == face.id
    polygon = sorted({len(curve) for curve in face.trimming_curves_2d})
    print(f"{face.id} | {face.surface.shape_name} | {polygon} | "
          f"{d['default'][on_face].max():.4f} | {d['fine'][on_face].max():.4f}")
# --8<-- [end:faces]

# --8<-- [start:dense]
# the same samples, kept inside trimming polygons of 200 points per curve (oriented as abs-hdf5 does)
for face in faces:
    polygons = []
    for loop in face.loops:
        for halfedge in loop.halfedges:
            _, uv = sampler.uniform_sample(halfedge.curve2d, 200, 200, 200)
            forward = halfedge.orientation_wrt_edge == face.surface_orientation
            polygons.append(uv if forward else uv[::-1])
    face.trimming_curves_2d = polygons
points, _ = sample(faces)
for run, mesh in meshes.items():
    print(f"{run}, 200-point polygons: {distance(points, mesh).max():.4f}")
# --8<-- [end:dense]
