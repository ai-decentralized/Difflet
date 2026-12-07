"""Offline compile of the attention block at the real shape (no device).

usage: compile_block.py [S] [HID] [CP] [dyn 0/1] [mode single|mm]
"""
import os
import sys
import time

import numpy as np
import ml_dtypes

sys.path.insert(0, os.path.dirname(__file__))
from nkitools import compile_only  # noqa: E402
from difflet.backends.neuron.ops_impl import magi2_attn_block as K  # noqa: E402

bf = ml_dtypes.bfloat16

S = int(sys.argv[1]) if len(sys.argv) > 1 else 3712
HID = int(sys.argv[2]) if len(sys.argv) > 2 else 3072
CP = int(sys.argv[3]) if len(sys.argv) > 3 else 16
DYN = (sys.argv[4] == "1") if len(sys.argv) > 4 else True
MODE = sys.argv[5] if len(sys.argv) > 5 else "single"
NS, L = 4, 2
H = HID // 128
cfg = K.AttnCfg(S=S, HID=HID, CP=CP, n_layers=L, n_slots=NS)
print("workspace MB", K.workspace_bytes(cfg) / 1e6)
args = (
    np.zeros((S, HID), bf), np.zeros((S, 96), np.float32), np.zeros((1, 4), np.int32), np.zeros((S, 1), np.int32),
    np.zeros((NS, HID, 3 * HID), bf), np.zeros((NS, HID, H), bf), np.zeros((NS, HID, HID), bf),
    np.ones((NS, 128), np.float32), np.ones((NS, 128), np.float32), np.zeros((L, H), np.float32),
    np.ones((L, H), np.float32), np.array([[0, 0, 1, 2]], np.int32),
)
slots = (0, 1, 2) if MODE == "mm" else (3, 3, 3)
kern = K.make_test_kernel(cfg, 0, slots, list(range(CP)), dynamic_lref=DYN)
t0 = time.time()
res = compile_only(kern, *args, lnc=int(os.environ.get("LNC", "2")))
res["wall_s"] = round(time.time() - t0, 1)
print(res)
st = os.path.join(res["work_dir"], "sg00", "instruction_stats.txt")
for cand in [st] + [os.path.join(res["work_dir"], d, "sg00", "instruction_stats.txt") for d in ("nc00", "nc01")]:
    if os.path.exists(cand):
        print(cand)
        print(open(cand).read())
