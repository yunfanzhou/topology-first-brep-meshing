# tutorials/larger-models.md: run_models.py on a folder of three models of data/models, the forward stage with
# one worker and with the default, and one part of a file with several.

# --8<-- [start:folder]
mkdir -p out/three_models
cp data/models/Block_hole.hdf5 data/models/00009595.hdf5 data/models/00007076.hdf5 out/three_models/
python run_models.py out/three_models out/three_models_out
# --8<-- [end:folder]

# --8<-- [start:workers]
python main.py data/models/00007076.hdf5 out/00007076_serial --workers 1
python main.py data/models/00007076.hdf5 out/00007076_parallel
cmp out/00007076_serial/fused.pkl out/00007076_parallel/fused.pkl && echo "the same mesh"
# --8<-- [end:workers]

# --8<-- [start:part]
python main.py data/simple/offset.hdf5 out/offset_part3 --part 3
python remeshing/remesh.py out/offset_part3
# --8<-- [end:part]
