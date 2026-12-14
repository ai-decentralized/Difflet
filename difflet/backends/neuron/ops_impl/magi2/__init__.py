"""MAGI-2 preview DiT giga kernel (one NKI trace per rank per denoising step).

Contract: difflet/backends/neuron/ops_impl/magi2/giga_contract.md. Modules: ``giga_cfg`` (static config, host tables),
``glue`` (mHC, norms, embedders, head), ``giga`` (entry kernel and layer loop), ``pack`` (weights from the checkpoint).
"""
