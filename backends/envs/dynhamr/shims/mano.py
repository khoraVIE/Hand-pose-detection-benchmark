"""A stand-in for the `mano` package that upstream's optim/base_scene.py imports and never uses.

Upstream's hand model is its own `body_model.MANO` (a smplx layer); this empty module only satisfies the import,
so the env does not need the unrelated `mano` package. The job puts this folder on sys.path.
"""
