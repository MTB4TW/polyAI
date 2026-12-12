"""Vec kernels for the polybots_extra groups (plan section 4, M5e-M5g). One module per group; each registers its
own `pbx.<group>` kernels with `kernels.register` when it is imported (nothing here imports them, so other groups'
modules can be added without touching this file).

M5e stateless groups in this package so far: `terrain`, `territory`, `opponent` (docs/batched-pipeline/m5e-f6.md).
"""
