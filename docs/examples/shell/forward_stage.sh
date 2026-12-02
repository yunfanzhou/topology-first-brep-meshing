# tutorials/forward-stage.md: the forward stage on Cylinder_Hole, one face first, then the whole model.

# --8<-- [start:patch]
python main.py data/simple/Cylinder_Hole.hdf5 out/Cylinder_Hole --patch 1
# --8<-- [end:patch]

# --8<-- [start:resume]
python main.py data/simple/Cylinder_Hole.hdf5 out/Cylinder_Hole --resume
# --8<-- [end:resume]

# --8<-- [start:run]
python main.py data/simple/Cylinder_Hole.hdf5 out/Cylinder_Hole_all
# --8<-- [end:run]

# --8<-- [start:files]
find out/Cylinder_Hole_all -type f | sort
# --8<-- [end:files]
