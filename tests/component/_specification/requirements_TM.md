# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

### Tolerances and metrics

**TM10.** Each output of each component path on a rank of instance A is compared to that of instance B taken as a reference (see [requirements_IA.md](requirements_IA.md) and [requirements_IB.md](requirements_IB.md); ranks are matched by their LOCAL_RANK value, reflect in rank log file names). Two comparison metrics are computed and asserted:
1. maximum absolute deviation (requires absolute tolerance value, default is `1e-10`) and
2. the relative L2 deviation (requires relative tolerance value, default is `1e-10`), relative to B. Zero in the denominator gives metric value of zero if the nominator is also zero, otherwise Inf.

For tensors, the cosine similarity is also computed but reported without an assertion. Int, bool, string or None values compared exactly. A Python float is compared as a 0-dimensional floating-point tensor. A NumPy array and a PIL image are compared as a tensor with the same values. An array or an image that torch cannot represent as a tensor, and an instance of a subclass of `numpy.ndarray` (for example a masked array), make the call UNSUPPORTED ([requirements_RL.md](requirements_RL.md): RL60).

**TM20.** Each output of each component path must be named in the configuration, and may have
a tolerance override. An output of a component that doesn't have a set name is an error, so
is a name that is not an output. The test function checks the names for each call when it loads the outputs of A and of B. A mismatch fails the test ([requirements_PM.md](requirements_PM.md): PM50). The message lists, for each call, the outputs without a name and the names without an output. The check runs in pytest, so it has no status.
*Rationale:* there must be a guarantee that the test itself has no mistake and that it tests each output.

**TM30.** The metrics are computed on the CPU in float64, separately for each rank and call. The test always
reports its metric values, also when it passes.

**TM35.** Outputs structure must be the same on A and B. Different output structure, or NaNs or Infs in any of A or B trigger the test case failure.

**TM40.** Output names use the path notation relative to the return value: `[0]` for an item of a tuple or a list, `.name` for
an attribute, `["key"]` for the item of a mapping with the string key `key`, and an empty name for a return value that is a leaf (TM10), for example a bare tensor. In `["key"]`, the key is written as `json.dumps(key)` with its default arguments writes it, so each string key has exactly one name, for example `["sample"]`. Nested containers flatten to their leaves, and the name of a leaf joins the parts, for example `[0]["sample"]`. A mapping with a key that is not a string has no output names, so a call with such an output is UNSUPPORTED (RL60). Only dataclass instances that are not mappings have attribute names: one `.name` for each field of `dataclasses.fields()`, in that order. Any object that is not a leaf of TM10, a tuple, a list, a mapping or such a dataclass instance makes the call UNSUPPORTED (RL60).

**TM50.** The proposed way to specify a list of component paths, outputs and tolerances, to a configuration call ([requirements_TD.md](requirements_TD.md): TD10) is as a python dictionary where keys are components paths and values are dictionaries mapping component output names to a named tuple (abs, rel) of tolerance overrides to apply.

**TM60.** For all calls of each test case, all computed metrics, thresholds and comparison results are logged to a permanent structured log file called "a metrics file". The file is meant to preserve a history of values and comparisons obtained for the test case calls and the harness never deletes that file; only creates it if absent and appends a record to it. Each record stores all information from a single test function run that was able to compute at least one metric value. The metrics file isn't updated otherwise.

**TM70.** Each metrics file record has these fields:
1. a UTC timestamp field with value in ISO 8601 `YYYY-MM-DDThh:mm:ssZ` format, and a schema version number.
2. the xDiT commit, and whether the working tree had uncommitted changes; For reruns, the user is responsible to ensure the commit corresponds to the version that created data on which the rerun worked.
3. the GPU architecture;
4. run mode (fresh, or rerun)
5. list of calls made, where each element (a call) has:
   1. a call identifier
   2. a dictionary mapping `<instance><rank_id>` (where `<instance>` is the usual A or B, and the `<rank_id>` is the usual decimal rank number) to a flag is fidelity check passed
   3. list of outputs, where each element (an output) has:
      1. output name
      2. metrics dictionary mapping a metric name to:
         - a dictionary that maps rank id to a metric value (if the metric doesn't have tolerance assigned, such as cosine similarity)
         - a tuple of tolerance value and a dictionary that maps rank id to a tuple of metric value and a flag if it is below the tolerance (if the metric has tolerance)

