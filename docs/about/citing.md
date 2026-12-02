# Citing

If you use the pipeline in academic work, please cite the paper that describes it,
[*Topology-First B-Rep Meshing*](https://cims.nyu.edu/gcl/papers/2026-brep-meshing.pdf) (ACM
Transactions on Graphics, SIGGRAPH Asia 2026):

```bibtex
@article{zhou2026topology,
  title   = {Topology-First B-Rep Meshing},
  author  = {Zhou, YunFan and Zint, Daniel and Izadyar, Nafiseh and Tao, Michael
             and Panozzo, Daniele and Schneider, Teseo},
  journal = {ACM Transactions on Graphics},
  year    = {2026}
}
```

The paper's volume, issue, pages and DOI are not published yet.

The code is at https://github.com/yunfanzhou/topology-first-brep-meshing.

## What the pipeline uses

| Part | What to cite or credit |
|---|---|
| The remeshing stage | wildmeshing-toolkit's isotropic remeshing: see the toolkit's [Citing](https://wildmeshing.github.io/wildmeshing-toolkit/about/citing/) page for its paper, *Declarative Specification for Unstructured Mesh Editing Algorithms* (ACM Transactions on Graphics, SIGGRAPH Asia 2022), and that of the isotropic remeshing. |
| The forward stage | [Mmg](https://github.com/MmgTools/mmg), which meshes the faces in their parameter domains. |
| The STEP converter | [cadmesh](https://github.com/better-step/cadmesh), which converts STEP files to the ABS HDF5 format (see [STEP files](../getting-started/step-files.md)). |
| The test models of `data/models` | the ABC dataset (Koch et al., *ABC: A Big CAD Model Dataset For Geometric Deep Learning*, CVPR 2019) and the Fusion 360 Gallery assembly dataset (Willis et al., *JoinABLe: Learning Bottom-up Assembly of Parametric CAD Joints*, CVPR 2022). |
