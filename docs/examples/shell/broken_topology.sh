# tutorials/checking-and-measuring.md: the topology check on the broken copy of python/break_topology.py.
# docs-example: needs python/break_topology.py

# --8<-- [start:check]
python check_topology.py data/simple/Box.hdf5 out/Box_broken || echo "exit status $?"
# --8<-- [end:check]

# the check must fail, with its message
python check_topology.py data/simple/Box.hdf5 out/Box_broken > out/Box_broken/check.txt && exit 1
grep "forward: topology FAILED" out/Box_broken/check.txt
