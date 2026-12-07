"""a2a bandwidth on 32 LNC2 ranks (one half trn2.48xlarge)."""
import nki
import nki.collectives as cc
import nki.isa as nisa
import nki.language as nl

W = 32


@nki.jit
def a2a(src, R: int):
    """src [W, C] bf16 per rank; R back-to-back all_to_all (collective_dim 0)."""
    rg = cc.ReplicaGroup([list(range(W))])
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    buf = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    sb = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=sb, src=src)
    for r in range(R):
        cc.all_to_all(srcs=[sb], dsts=[buf], replica_group=rg, collective_dim=0)
    t = nl.ndarray((1, 16), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=buf[0:1, 0:16])
    nisa.dma_copy(dst=dst[0:1, 0:16], src=t)
    return dst


def _groups(kind):
    if kind == "chip":  # 8 groups of the 4 ranks of one chip
        return [[4 * c + i for i in range(4)] for c in range(8)]
    if kind == "xchip":  # 4 groups of 8 ranks, one rank per chip
        return [[4 * c + i for c in range(8)] for i in range(4)]
    return [list(range(W))]


@nki.jit
def a2a_g(src, R: int, kind: str):
    """all_to_all inside replica groups (kind: chip | xchip | all); src [G, C] with G = group size."""
    rg = cc.ReplicaGroup(_groups(kind))
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    buf = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    sb = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=sb, src=src)
    for r in range(R):
        cc.all_to_all(srcs=[sb], dsts=[buf], replica_group=rg, collective_dim=0)
    t = nl.ndarray((1, 16), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=buf[0:1, 0:16])
    nisa.dma_copy(dst=dst[0:1, 0:16], src=t)
    return dst


@nki.jit
def ag(src, R: int):
    """all_gather over all 32 ranks: src [1, C] -> [32, C]."""
    rg = cc.ReplicaGroup([list(range(W))])
    C = src.shape[1]
    dst = nl.ndarray((1, 16), dtype=src.dtype, buffer=nl.shared_hbm)
    buf = nl.ndarray((W, C), dtype=src.dtype, buffer=nl.private_hbm)
    sb = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=sb, src=src)
    for r in range(R):
        cc.all_gather(srcs=[sb], dsts=[buf], replica_group=rg, collective_dim=0)
    t = nl.ndarray((1, 16), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=buf[0:1, 0:16])
    nisa.dma_copy(dst=dst, src=t)
    return dst


@nki.jit
def perm(src, R: int, shift: int):
    """collective_permute: every rank sends src [1, C] to rank (r + shift) % 32."""
    pairs = [(r, (r + shift) % W) for r in range(W)]
    dst = nl.ndarray((1, 16), dtype=src.dtype, buffer=nl.shared_hbm)
    buf = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    sb = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=sb, src=src)
    for r in range(R):
        cc.collective_permute(srcs=[sb], dsts=[buf], source_target_pairs=pairs)
    t = nl.ndarray((1, 16), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=buf[0:1, 0:16])
    nisa.dma_copy(dst=dst, src=t)
    return dst


@nki.jit
def a2av(src, R: int):
    """all_to_all_v over 32 ranks with static equal counts (C elements to each peer), metadata from HBM input."""
    rg = cc.ReplicaGroup([list(range(W))])
    C = src.shape[1]
    dst = nl.ndarray((1, 16), dtype=src.dtype, buffer=nl.shared_hbm)
    buf = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    sb = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=sb, src=src)
    meta = nl.ndarray((3, W), dtype=nl.uint32, buffer=nl.private_hbm)
    for row, (step, off) in enumerate(((0, C), (C, 0), (0, C))):  # send counts, send displs, recv counts
        m = nl.ndarray((1, W), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.iota(m, pattern=[[step, W]], offset=off)
        nisa.dma_copy(dst=meta[row:row + 1, :], src=m)
    for r in range(R):
        cc.all_to_all_v(srcs=[sb], dsts=[buf], replica_group=rg, metadata_tensor=meta, recv_counts_known=True)
    t = nl.ndarray((1, 16), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=buf[0:1, 0:16])
    nisa.dma_copy(dst=dst, src=t)
    return dst
