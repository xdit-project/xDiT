# CPU probe from `tests/component` with `python -IB`

```python
import sys
sys.path[:0]=['.','../..']
from harness.settings import merge_settings,instance_settings_a
from harness.ci_shared import build_flags
from xfuser.cli import _launcher_parser, get_nproc_per_node,extract_torchrun_args,_shortened_launcher_flag
p=_launcher_parser()
s=instance_settings_a(merge_settings({},dict(name='sample',model='wan2_2',args={'attention_backend':['sdpa','--ulysses_degree','2']}))).settings
for i in range(2):
    flags=build_flags(s['model'],s['args'])
    v,r=extract_torchrun_args(flags)
    x=p.parse_args(flags)
    print(flags,v,_shortened_launcher_flag(p,r),x.attention_backend,get_nproc_per_node(x))
    s['args'].update(attention_backend='sdpa_efficient',gemm_quantization='none')
```
