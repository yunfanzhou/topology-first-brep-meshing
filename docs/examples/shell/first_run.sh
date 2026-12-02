# getting-started/first-run.md: the Box of data/simple through both stages and the topology check.

# --8<-- [start:forward]
python main.py data/simple/Box.hdf5 out/Box --error_rel 0.05
# --8<-- [end:forward]

# --8<-- [start:remesh]
python remeshing/remesh.py out/Box --len_rel 0.05
# --8<-- [end:remesh]

# --8<-- [start:check]
python check_topology.py data/simple/Box.hdf5 out/Box
# --8<-- [end:check]
