"""Geometric triage for kinase docking poses.

Turns a docking run into a table you can sort, instead of poses you have to
inspect one at a time. Flags poses that cannot be physically real, reports what
each compound touches in the pocket, and says whether the receptor itself is
behaving well enough for the verdicts to mean anything.

    from kinase_pose_triage import pose_table, receptor_quality

    rows = pose_table.build("poses_pv.sdfgz", pocket, residues)
    quality = receptor_quality.assess(r.worst_overlap for r in rows)

Command line:

    kinase-pose-triage poses_pv.sdfgz --residues receptor.txt -o compounds.csv
    kinase-crystal-reference 6Q4G.pdb HJK --chain A

The clash threshold is calibrated on six kinase crystal structures, included in
benchmark/crystal_reference.csv and wired into the test suite. See the README
for what is validated, what failed, and which evidence is reproducible here.
"""

__version__ = "1.2.0"

__all__ = [
    "__version__",
    "contacts",
    "crystal_reference",
    "klifs_pocket",
    "pose_table",
    "read_maestro",
    "receptor_quality",
    "triage",
]


def __getattr__(name):
    """Import submodules lazily so `import kinase_pose_triage` stays cheap."""
    if name in __all__:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
