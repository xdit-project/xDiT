# Component paths

See [component_paths.md](component_paths.md)

## 6. Counters, selection and call identifiers

### 6.1 Counters

1. Each tracked element of the paths without a path error has one counter for all paths ([requirements_CP.md](requirements_CP.md): CP80). The counter is 0
   before the run. Only the calls with counting on change it (CP80.1).
2. At a call of an element, the interception (CP80.2):
   1. adds 1 to the counter of the element;
   2. sets the counters of its children, of their children, and so on, to 0 ([component_paths_3.md](component_paths_3.md): 3.4);
   3. then checks the selection (item: 6.2).
3. Thus the first call has the number 1. The counter of an element is 0 while the element was not called since the
   last call of its parent (CP80.3, CP60).
4. Every call counts, whatever code makes it (CP80.4, CP110, [component_paths_7.md](component_paths_7.md): 7). A call during an open call of the same
   element counts like any other call.

### 6.2 Selection

1. A call of an element E is selected by a case C if both conditions are true (CP90):
   1. E is the last element of the path of C;
   2. for each tracked element of the path of C that has a call number, the counter of that element is equal to the
      call number.

   An element without a call number accepts any value of its counter (CP50).
2. The tracker keeps, for each element, the cases whose last element it is. At most one of them selects a call
   ([component_paths_4.md](component_paths_4.md): 4.4.6). If two cases select one call, the tracker has a defect: it raises an exception. The
   exception passes through the code that calls the element, so it usually ends the rank as a crash ([requirements_IA.md](requirements_IA.md): IA80).
3. A path without call numbers selects all calls of its last element. Its case checks every call, and it fails if one
   call fails (CP50).
4. Examples with the configurations of [index.md](index.md): 2.2.3, where `pipe.transformer` has 4 calls and
   `pipe.transformer_2` has 6 calls ([test_definition_3_3.md](test_definition_3_3.md): 3.3):
   1. `pipe.transformer_2:5` selects the fifth call of `transformer_2`;
   2. `pipe.transformer:3.blocks[0]` selects the calls of block 0 during the third call of the transformer;
   3. `pipe.vae:0.decode` selects the calls of `decode` while the counter of `vae` is 0 (CP60, CP130). A search for
      `self.vae(` and `vae(` in the Wan pipelines of xDiT and of diffusers, in `wan.py` and in `vae_manager.py` finds no
      call of `vae` itself, so these are expected to be all calls of `decode`.

### 6.3 Call identifiers

1. The call identifier of a selected call is the path of its case in which each tracked element carries the value of
   its counter at the time of the call, after the update of item: 6.1.2 (CP100). Elements that are not
   callable carry no number. The names and the indexes stay as the path writes them. Examples:
   1. `pipe:1.transformer:3.blocks[0]:1`: the first call of block 0 during the third call of the transformer during
      the first call of `pipe`;
   2. `pipe:1.vae:0.decode:1`: the first call of `decode`, when the run never called `vae` itself (CP100, CP130);
   3. `pipe:1.scheduler.step:7`: the seventh call of `step` during the first call of `pipe`. The scheduler is not
      callable, so it carries no number.
2. A call identifier is unique in a run. Along the tracked elements of one path, the tuple of the counters only grows
   in lexicographic order, because a call of an element resets only the counters of the elements after it on the
   same paths (CP80.5, rationale). Two cases on one element with disjoint call numbers give different identifiers.
3. A and B give the same identifiers when they make the same calls in the same order (CP100).
4. A call identifier selects exactly its call when it is used as a path, because each tracked element in it has a call
   number. Thus the user can copy a call identifier from a report into `components`.
5. The call identifier goes into the rank logs as `call=` ([requirements_RL.md](requirements_RL.md): RL10), and into the names of the data files, encoded with
   [requirements_FD.md](requirements_FD.md): FD40 ([requirements_TD.md](requirements_TD.md): TD75).
