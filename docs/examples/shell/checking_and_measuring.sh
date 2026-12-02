# tutorials/checking-and-measuring.md: four models of data/simple through both stages and the topology check,
# then the evaluation scripts on the folder of their outputs.

# --8<-- [start:run]
for m in Box Cylinder_Hole Cylinder_Hole_Fillet_Chamfer extrusion; do
    python main.py data/simple/$m.hdf5 out/simple/$m
    python remeshing/remesh.py out/simple/$m
    python check_topology.py data/simple/$m.hdf5 out/simple/$m
done
# --8<-- [end:run]

# --8<-- [start:distance]
python get_distance.py -i out/simple --cad-root data/simple -o out/simple_distance.csv
# --8<-- [end:distance]

# --8<-- [start:metrics]
python get_metrics.py -i out/simple -o out/simple_metrics.csv
# --8<-- [end:metrics]
