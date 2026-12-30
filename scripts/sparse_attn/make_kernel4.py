"""keylist_kernel4.py = keylist_kernel3.py plus an optional key bound (keys at row >= bound masked)."""
import os
import sys

here = os.path.dirname(os.path.abspath(sys.argv[1])) if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(here, "keylist_kernel3.py")).read()
edits = [
    # 1. the mask constant of the bounded dense fork
    ("from difflet.backends.neuron.ops_impl.attention_const_max_kernel import _shard_inputs\n",
     "from difflet.backends.neuron.ops_impl.attention_const_max_kernel import _MASK_BIG, _shard_inputs\n"),
    # 2. the core takes a per-tile shift
    ("""    softmax_max: Union[float, nl.NkiTensor],
    softmax_scale: Optional[float] = None,
) -> None:
    \"\"\"One query block over ``num_tiles`` gathered K/V tiles.
""",
     """    softmax_max: Union[float, nl.NkiTensor],
    softmax_scale: Optional[float] = None,
    tile_max: Optional[nl.NkiTensor] = None,
) -> None:
    \"\"\"One query block over ``num_tiles`` gathered K/V tiles.

    tile_max: None, or [128, num_tiles] f32 @ SBUF, the pre-signed shift of key p of tile t (the
    shift, plus the mask constant where that key's row is at or past the key bound): column t
    serves tile t's exp, as the bounded dense fork's per-K-tile max.
"""),
    # 3. the exp reads its tile's column
    ("""                if softmax_max_is_scalar:
                    tile_softmax_max = softmax_max
                else:
                    tile_softmax_max = softmax_max[0:_P, :]
""",
     """                if tile_max != None:
                    tile_softmax_max = tile_max[0:_P, kv_tile_idx : kv_tile_idx + 1]
                elif softmax_max_is_scalar:
                    tile_softmax_max = softmax_max
                else:
                    tile_softmax_max = softmax_max[0:_P, :]
"""),
    # 4. the kernel takes the bound
    ("""    softmax_scale: Optional[float] = None,
    group: int = 16,
) -> nl.NkiTensor:
""",
     """    softmax_scale: Optional[float] = None,
    group: int = 16,
    key_bound: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
"""),
    ("""        group: key tiles per gather.
""",
     """        group: key tiles per gather.
        key_bound: None, or [N, S_q, 1] int32 @ HBM, attention_cte's ``bound_max`` layout read as
            a key-prefix bound (the bounded dense fork's contract): head n attends key rows
            [0, key_bound[n, 0]) of the listed tiles; rows 0..127 of each head are read.
"""),
    ("    q_local, o_local, _, _, _ = _shard_inputs(q, k, v, o, q_layout=_SEQ)\n",
     """    if key_bound != None:
        kernel_assert(tuple(key_bound.shape) == (N, S_q, 1) and S_q >= _P, "key_bound must be [N, S_q >= 128, 1]")
    q_local, o_local, _, _, bound_local = _shard_inputs(q, k, v, o, q_layout=_SEQ, key_bound=key_bound)
"""),
    # 5. per head: the bound as a [128, 1] f32 operand
    ("""        head_offset = (head_start + head_idx) * S_k * d
""",
     """        head_offset = (head_start + head_idx) * S_k * d
        bound = None
        if key_bound != None:
            bound_i32 = nl.ndarray(shape=(_P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=bound_i32, src=bound_local[head_idx][0:_P, 0:1])
            bound = nl.ndarray(shape=(_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=bound, src=bound_i32)
"""),
    # 6. per query block: each gathered key's shift, from its row in the K table
    ("""            num_output_tiles = div_ceil(sq_block_size, _O_TILE_SIZE)
            o_aug_psums = nt.psum_pool(tile_size=(_O_TILE_SIZE, d + 1), element_shape=(sq_block_size, d + 1))
            _core_gathered(
""",
     """            tile_max = None
            if key_bound != None:
                # k_idx[b, p, t] is the row of key p of tile t: its shift is M, plus BIG (in the
                # exp's sign) where row >= bound, as _key_bound_max builds it from a key iota.
                k_row_i32 = nl.ndarray(shape=(_P, num_tiles), dtype=nl.int32, buffer=nl.sbuf)
                nisa.dma_copy(dst=k_row_i32, src=k_idx[q_block_idx])
                k_row = nl.ndarray(shape=(_P, num_tiles), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=k_row, src=k_row_i32)
                big = _MASK_BIG if _has_vector_engine_exp() else -_MASK_BIG
                tile_max = nl.ndarray(shape=(_P, num_tiles), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tile_max, data=k_row, op0=nl.greater_equal, operand0=bound,
                                   op1=nl.multiply, operand1=big)
                nisa.tensor_scalar(dst=tile_max, data=tile_max, op0=nl.add, operand0=shift)

            num_output_tiles = div_ceil(sq_block_size, _O_TILE_SIZE)
            o_aug_psums = nt.psum_pool(tile_size=(_O_TILE_SIZE, d + 1), element_shape=(sq_block_size, d + 1))
            _core_gathered(
"""),
    ("""                softmax_max=shift,
                softmax_scale=softmax_scale,
            )
            for output_tile_idx in range(num_output_tiles):""",
     """                softmax_max=shift,
                softmax_scale=softmax_scale,
                tile_max=tile_max,
            )
            for output_tile_idx in range(num_output_tiles):"""),
    ("# run time), a group of tiles per transfer, as nkilib's attention_tkg gathers its K/V blocks.\n",
     "# run time), a group of tiles per transfer, as nkilib's attention_tkg gathers its K/V blocks.\n"
     "# keylist_kernel4: keylist_kernel3 plus an optional key-prefix bound (generated by make_kernel4.py).\n"),
]
print("found:", [s.count(old) for old, _ in edits])
for old, new in edits:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(os.path.join(here, "keylist_kernel4.py"), "w").write(s)
