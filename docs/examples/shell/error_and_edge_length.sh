# tutorials/error-and-edge-length.md: Cylinder_Hole_Fillet at three values of --error_rel and four of --len_rel,
# with the Hausdorff distance and the triangles' angles of each result.

# --8<-- [start:error_rel]
for e in 0.01 0.001 0.0001; do
    python main.py data/simple/Cylinder_Hole_Fillet.hdf5 out/error_rel/$e --error_rel $e
    python remeshing/remesh.py out/error_rel/$e
done
# --8<-- [end:error_rel]

# --8<-- [start:len_rel]
for l in 0.1 0.05 0.02 0.01; do
    mkdir -p out/len_rel/$l
    cp out/error_rel/0.001/fused.pkl out/len_rel/$l/
    python remeshing/remesh.py out/len_rel/$l --len_rel $l
done
# --8<-- [end:len_rel]

# --8<-- [start:measure]
for d in error_rel len_rel; do
    python get_distance.py -i out/$d --cad-root data/simple/Cylinder_Hole_Fillet.hdf5 -o out/${d}_distance.csv
    python get_metrics.py -i out/$d -o out/${d}_metrics.csv
done
# --8<-- [end:measure]
