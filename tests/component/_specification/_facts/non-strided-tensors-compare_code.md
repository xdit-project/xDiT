# Code of the experiment of [non-strided-tensors-compare.md](non-strided-tensors-compare.md)

Only the cases were recorded; the loop over them is described by the comment.

```python
import io, torch
x = torch.arange(6.0).reshape(2, 3)
cases = {
    "sparse_coo": x.to_sparse(),
    "nested": torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)]),
    "nested_strided_layout": torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], layout=torch.strided),
    "meta": torch.empty(2, 3, device="meta"),
}
# for each: torch.save() + torch.load(weights_only=False); the byte view; torch.equal(t, t)
```
