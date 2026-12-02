# Meshes every part of a model with several parts (data/models/00004066.hdf5, three solids of one STEP file), one
# output directory per part, as docs/getting-started/step-files.md shows (Models with several parts).

# --8<-- [start:count]
python -c "import abs; print(len(abs.read_parts('data/models/00004066.hdf5')))"
# --8<-- [end:count]

# --8<-- [start:parts]
for part in 0 1 2; do
    python main.py data/models/00004066.hdf5 out/00004066/part_$part \
        --part $part --error_rel 0.001
    python remeshing/remesh.py out/00004066/part_$part --len_rel 0.05
done
# --8<-- [end:parts]

# --8<-- [start:check]
python check_topology.py data/models/00004066.hdf5 out/00004066/part_0
# --8<-- [end:check]
