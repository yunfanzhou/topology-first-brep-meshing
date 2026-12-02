# tutorials/remeshing-stage.md: Cylinder_Hole_Fillet remeshed with the defaults, with --len_rel 0 and with
# --cleanup_angle 30, each from a copy of the same fused.pkl, then the topology check.

# --8<-- [start:run]
python main.py data/simple/Cylinder_Hole_Fillet.hdf5 out/remesh/default
python remeshing/remesh.py out/remesh/default
# --8<-- [end:run]

# --8<-- [start:average]
mkdir -p out/remesh/average
cp out/remesh/default/fused.pkl out/remesh/average/
python remeshing/remesh.py out/remesh/average --len_rel 0
# --8<-- [end:average]

# --8<-- [start:cleanup]
mkdir -p out/remesh/cleanup
cp out/remesh/default/fused.pkl out/remesh/cleanup/
python remeshing/remesh.py out/remesh/cleanup --cleanup_angle 30
# --8<-- [end:cleanup]

# --8<-- [start:check]
python check_topology.py data/simple/Cylinder_Hole_Fillet.hdf5 out/remesh/cleanup
# --8<-- [end:check]
