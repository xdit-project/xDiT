# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 9. The outputs that the test compares

For each call and each rank r, the test function compares the outputs of A with the outputs of B ([requirements_TM.md](requirements_TM.md): TM10, [requirements_PM.md](requirements_PM.md): PM60):

- the outputs of A: the outputs file of the capture of rank r of A ([instance_a_5_4.md](instance_a_5_4.md): 5.4). Its basename is the item of the
  second list of `files=` of the DUMPED record of the call in the rank log of rank r of A ([instance_a_5_2.md](instance_a_5_2.md): 5.2.4.4);
- the outputs of B: the outputs file of the replay of the inputs of A on rank r of B ([instance_a_7_2.md](instance_a_7_2.md): 7.2.4). Its basename is
  the field `file=` of the REPLAYED record of the call in the rank log of rank r of B.

The test function reads both files with `read_outputs()` ([instance_a_7_4.md](instance_a_7_4.md): 7.4.2), so it gets them on the CPU, as a `dict` from
the output names of TM40 to the leaves (note that empty containers produce no keys under leaf-only TM40 flattening, as
in [instance_a_7_7.md](instance_a_7_7.md): 7.7.3). The pairs of ranks follow PM20: DUMPED in A and REPLAYED in B. [checks.md](checks.md) describes the
checks.

Reasons:

1. A saves no outputs of its replay. FIDELITY_PASSED shows that the replay of A gives bitwise the outputs of the
   capture (instance_a_7_7.md: 7.7). When the fidelity check override flag of A is set ([requirements_IA.md](requirements_IA.md): IA50), the outputs of the capture are what
   production computed, also when the replay differs.
2. The outputs of the capture of B come from the inputs of B, which differ from the inputs of A ([requirements_IB.md](requirements_IB.md): IB40). The replay of
   the inputs of A gives the outputs of B for the inputs of A ([requirements_RL.md](requirements_RL.md): RL90).
3. RL120 deletes the outputs file of the capture of B when the call settles. The outputs file of the replay is not a
   file of the DUMPED record, so RL120 and [requirements_TD.md](requirements_TD.md): TD150 do not delete it.
