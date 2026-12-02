# tutorials/checking-and-measuring.md: revolution.hdf5 at the defaults and at much finer settings, and
# get_distance.py on both: about the same distance, set by the sampling rather than by the meshes.

# --8<-- [start:run]
python main.py data/simple/revolution.hdf5 out/floor/default
python remeshing/remesh.py out/floor/default
python main.py data/simple/revolution.hdf5 out/floor/fine --error_rel 0.0001
python remeshing/remesh.py out/floor/fine --len_rel 0.01
python get_distance.py -i out/floor --cad-root data/simple/revolution.hdf5 -o out/floor_distance.csv
cat out/floor_distance.csv
# --8<-- [end:run]
