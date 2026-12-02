# tutorials/checking-and-measuring.md: a copy of the Box's fused.pkl with one triangle moved to the face across
# a B-rep edge, which check_topology.py rejects (shell/broken_topology.sh).
# docs-example: needs shell/first_run.sh
import os
import pickle

# --8<-- [start:break]
with open("out/Box/fused.pkl", "rb") as f:
    V, F, patch_to_fids, chains, corners = pickle.load(f)

face_of = {t: p for p, triangles in patch_to_fids.items() for t in triangles}
edge = min(chains)
a, b = chains[edge][0], chains[edge][1]  # the first segment of the edge's chain
t, across = [t for t, tri in enumerate(F) if a in tri and b in tri]  # the triangles on either side of it
p, q = face_of[t], face_of[across]
patch_to_fids[p] = [x for x in patch_to_fids[p] if x != t]
patch_to_fids[q] = list(patch_to_fids[q]) + [t]

os.makedirs("out/Box_broken", exist_ok=True)
with open("out/Box_broken/fused.pkl", "wb") as f:
    pickle.dump((V, F, patch_to_fids, chains, corners), f)
print(f"triangle {t} moved from face {p} to face {q}, across edge {edge}")
# --8<-- [end:break]
