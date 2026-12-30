# Experiment of quant-off-breaks-ci-settings.md

Run with `python ci_probe.py <mode> <backend> gfx950 <result>.json`. The mode is `A` (no change), `B` (all removals),
`B-minimal` (item: fact 2) or `B-without:<key>,...`.

```python
# Builds the runner object of each CI entry without weights on the CPU, for A (layer 2) or B (layers 2 and 3).
# usage: ci_probe.py <mode: A|B|B-minimal|B-without:<key,...>> <backend> <arch> <out.json>
import sys, os, json, glob, copy, contextlib, io, traceback
sys.path.insert(0, "/app/xDiT/tests/component")
mode, backend, arch, out = sys.argv[1:5]
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RANK", "0"); os.environ.setdefault("MASTER_ADDR", "localhost"); os.environ.setdefault("MASTER_PORT", "12355")
BLOCK = "aiter flash_attn flash_attn_interface flash_attn_3 flex_block_attn sageattention sol_attn transformer_engine spas_sage_attn flashinfer flydsl mori".split()
if mode != "A":
    for n in BLOCK: sys.modules[n] = None
from harness import settings as S
from harness.ci_shared import read_entries, build_flags
REMOVE = """gemm_config use_fp8_text_encoder fp8_precision_override_prefix_patterns fp8_precision_override_suffix_patterns
use_int8_gemms use_fp8_gemms use_fp4_gemms cache_method cache_config use_teacache use_fbcache use_fp8_comms fp8_comms_scale
fp8_comms_safety_factor use_hybrid_attn_schedule hybrid_attn_low_precision_backend hybrid_attn_high_precision_backend
num_hybrid_attn_high_precision_steps hybrid_attn_schedule use_hybrid_gemm_schedule num_hybrid_gemm_high_precision_steps
solattn_beta solattn_beta_schedule solattn_tilt_rank sparseattn_block_size mha_v4_kv_splits use_sparseattn_head_balance
use_spargeattn_head_balance attention_a2a attention_a2a_hadamard attention_a2a_output ulysses_a2a ulysses_sdma_head_groups
ulysses_sdma_group_streams ulysses_sdma_overlap_qkv vdn_window_backend cross_attention_backend""".split()
SET = {"attention_backend": backend, "gemm_quantization": "none"}
if mode == "B-minimal": REMOVE = ["cross_attention_backend"]
if mode.startswith("B-without:"):
    drop = mode.split(":")[1].split(",")
    REMOVE = [r for r in REMOVE if r not in drop]; SET = {k: v for k, v in SET.items() if k not in drop}
import torch, torch.distributed as dist
from xfuser.config.args import xFuserArgs, FlexibleArgumentParser
import xfuser.core.attention.requirements as R
R._arch_of.cache_clear()
R.device_arch = lambda: arch
import xfuser.core.distributed as D
import xfuser.config.config as CC
CC.HAS_LONG_CTX_ATTN = True
D.init_distributed_environment = lambda *a, **k: None
dist.is_initialized = lambda: True
WS = [1]
dist.get_world_size = lambda *a, **k: WS[0]
dist.get_rank = lambda *a, **k: 0
from xfuser.model_executor.models.runner_models import base_model as BM
import xfuser.model_executor.models.runner_models as RM
BM.device_arch = lambda: arch
import xfuser.model_executor.models.runner_models.loading.contracts as C
from xfuser.envs import _is_cuda
from xfuser.core.attention import registry
res = {}
for f in sorted(glob.glob("/app/.ci/benchmark_configs/*.yaml")):
    for e in read_entries(f):
        key = f"{os.path.basename(f)}:{e['name']}"
        try:
            merged = S.merge_settings(e, None)
        except Exception as x:
            res[key] = f"merge: {type(x).__name__}: {x}"; continue
        if mode == "A": inst = S.instance_settings_a(merged)
        else: inst = S._apply_layers(merged, {**S._FORCED_ARGS, **SET}, tuple(REMOVE))
        s = inst.settings
        a = dict(s["args"]); n = s.get("num_gpus") or 1
        deg = 1
        for d in ("ulysses_degree","ring_degree","pipefusion_parallel_degree","data_parallel_degree"): deg *= int(a.get(d, 1))
        deg *= 2 if a.get("use_cfg_parallel") else int(a.get("cfg_parallel_degree", 1) or 1)
        if s.get("num_gpus") is None: n = deg
        n = int(a.pop("nproc_per_node", n)); WS[0] = n; os.environ["WORLD_SIZE"] = str(n)
        buf = io.StringIO(); stage = "parse"
        try:
            with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
                p = xFuserArgs.add_runner_args(FlexibleArgumentParser(description="x"))
                ns = p.parse_args(build_flags(s["model"], a))
                p2 = xFuserArgs.add_runner_args(FlexibleArgumentParser(description="x"))
                exp = p2.parse_args(inst.expected_flags)
                bad = [d for d in inst.expected_fields if getattr(ns, d, None) != getattr(exp, d, None)]
                if bad: raise RuntimeError(f"expected_fields differ: {bad}")
                stage = "from_runner_args"; cfg = xFuserArgs.from_runner_args(vars(ns))
                stage = "create_config"; cfg.create_config()
                stage = "model"; cls = BM.MODEL_REGISTRY.get(cfg.model)
                if cls is None: raise KeyError("not in MODEL_REGISTRY")
                m = cls(cfg)
                stage = "contracts"
                C.assert_requested_materialization_is_honoured(cfg, world_size=n)
                C.assert_offload_is_compatible_with_sharding(cfg)
                C.select_effective_materialization_mode(cfg, world_size=n)
                C.select_runtime_quantization(cfg, aiter_fp8_active=False, cuda_active=_is_cuda())
                stage = "ok"
            res[key] = f"ok attn={cfg.attention_backend} cross={cfg.cross_attention_backend} gemm={cfg.gemm_quantization_spec} fp8={cfg.use_fp8_gemms} splits={cfg.mha_v4_kv_splits}"
        except BaseException as x:
            msg = str(x).splitlines()[0][:230] if str(x) else ""
            if isinstance(x, SystemExit): msg = buf.getvalue().strip().splitlines()[-1][:230]
            res[key] = f"{stage}: {type(x).__name__}: {msg}"
json.dump(res, open(out, "w"), indent=1)
ok = sum(v.startswith("ok") for v in res.values())
print(mode, backend, arch, "entries", len(res), "ok", ok)
import collections
c = collections.Counter(v if not v.startswith("ok") else "ok" for v in res.values())
for k, v in c.most_common(): print("  ", v, k)
```
