# CPU probe for [the random-number state of fake pipeline replays](fake-pipe-replay-state.md)

Run from the xDiT checkout root at the revision in the description. The output of the comparison gives the variant, the input file and whether the saved output equals the calculation from A. Check that both pytest commands pass and that each variant prints four comparisons.

```bash
cd tests/component || exit 1
 CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -u - <<'PY'
import tempfile,shutil,subprocess,sys,os
from pathlib import Path
with tempfile.TemporaryDirectory(dir='/tmp') as td:
    d=Path(td)/'harness'
    shutil.copytree('harness', d,ignore=shutil.ignore_patterns('__pycache__','_temp','.pytest_cache'))
    def run(tag, names):
        print(tag,flush=True)
        test=subprocess.run([sys.executable,'-m','pytest','-q','--tb=short','-p','no:cacheprovider','--basetemp='+td+'/'+tag,*names],cwd=d/'harness_tests',env={**os.environ,'PYTHONPATH':td})
        print(test.returncode)
    p=d/'replay.py'
    s=p.read_text()
    key='        return _Data(args, kwargs, read.rng_states,'
    assert s.count(key)==1
    p.write_text(s.replace(key,'''        if replay.kind is _REPLAY_OF_A:
            read.rng_states = read_inputs(self._path(data_file_name("B", self._rank, replay.call_id, INPUTS_CONTENT_ID))).rng_states
'''+key))
    run("wrongstate",['cpu/test_rank_a_then_b.py','cpu/test_replay.py'])
    p.write_text(s)
    run("control",['cpu/test_rank_a_then_b.py'])
    import torch
    from harness.data_files import read_inputs,read_outputs
    for tag in ('wrongstate','control'):
        for a in sorted((Path(td)/tag).rglob('A_?_pipe@?_inputs.pt')):
            r=read_inputs(a)
            g=torch.Generator().set_state(r.rng_states[0])
            x=r.args[0].float()
            y=2*x+1+torch.rand(x.shape,generator=g,dtype=x.dtype)
            b=a.parent/('B'+a.name[1:].replace('inputs.pt','replay.pt'))
            if b.exists():
                [out]=read_outputs(b).values()
                print(tag, a.name, torch.equal(y,out))
PY
```
