# Step 11: `resolve_paths` stages 2 and 3

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Add to `resolve_paths()` stage 2, which fixes one parent for each tracked element,
   and stage 3, which finds the paths that overlap.
2. **Prerequisites.** Step 01: E01.1 and E01.2 are defined. Step 10.
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated: [component_paths_1.md](../component_paths_1.md): 1.4.2).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_path_resolution.py` (suggested).
4. **Authoritative references.**
   1. Requirements: CP80.5 ([requirements_CP.md](../requirements_CP.md)), CP85.4, CP120, CP140.
   2. Up-to-date specification: [component_paths_3.md](../component_paths_3.md): 3.3-3.4 and [component_paths_4.md](../component_paths_4.md): 4.1, 4.3-4.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.2).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Stage 2** (component_paths_4.md: 4.3; CP80.5).
      1. The function goes through the paths that passed stage 1 in the order of `case_ids`. In each path, it
         goes through the tracked elements from left to right and computes the parent of each element: the
         nearest tracked element before it in the path, or none (component_paths_3.md: 3.4.1). Elements that are not callable
         do not count. "None" is also a parent. The function compares elements by their identity (component_paths_3.md: 3.3).
      2. If an earlier path, or an earlier position in the same path, fixed another parent for an element, the
         path has a path error. The reason names the element and the path that fixed the other parent, and it
         says that another configuration can test the path (component_paths_4.md: 4.3.3).
      3. Otherwise the path fixes the parents of its elements that have no fixed parent (component_paths_4.md: 4.3.4).
      4. A path with a path error of this stage fixes no parent (component_paths_4.md: 4.3.5).
      5. A path that passes this stage keeps the parents that it fixed, also if stage 3 gives it a path error
         (component_paths_4.md: 4.3.6).
   2. **Stage 3** (component_paths_4.md: 4.4; CP120).
      1. The function groups the paths that passed stage 2 by the identity of their last element.
      2. Two paths of a group are disjoint if one tracked element has a call number in both paths and the two
         numbers differ. Otherwise they overlap (component_paths_4.md: 4.4.3).
      3. Each path that overlaps another path of its group has a path error. The reason names all paths that it
         overlaps (component_paths_4.md: 4.4.4).
   3. **Result.** `errors` holds the reasons of all three stages. The resolved paths without a path error hold
      the parents of their elements (component_paths_4.md: 4.1.3). Each reason starts with the requirement ID and names the
      element as the path writes it (component_paths_4.md: 4.5).
   4. The checks see only the given case identifiers, so the result can depend on the selection (component_paths_4.md: 4.1.4).
      The code has no check against this.
   5. This step does not write the UNRESOLVABLE_PATH records (Step 25), and it does not install an interception
      (Step 12).
7. **Estimated production code lines.** About 55-65.
8. **Required tests.** The tests use the fake objects of Step 10.
   1. Stage 2: the result depends on the order of the paths; a path with a parent error fixes no parent, so a
      later path with the same element passes; the parent none (`a.f`, then `pipe.a.f`, where the runner model
      object and `pipe` hold the same callable object `a`); one element two times in one path (`pipe.a.b.a`,
      where `b` is not callable and holds a reference back to `a`); two pipelines that hold the same module
      (`pipe.transformer:1`, then `second_pipe.transformer:2`); a path keeps the parents that it fixed when stage
      3 gives it a path error. The reason starts with `CP80.5`, names the element and the earlier path, and says
      that another configuration can test the path (component_paths_4.md: 4.5).
   2. Stage 3: the disjoint pairs and the overlapping pairs of the examples of
      component_paths_4.md: 4.4.5. The reason of a path starts with `CP120` and
      names every path that it overlaps.
   3. A path with a path error of stage 1 does not take part in stages 2 and 3.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_path_resolution.py` ([harness_tests.md](../harness_tests.md): 3.3).
   2. Checklist:
      1. the order of the three stages, and the rules of the parents, agree with
         component_paths_4.md: 4.1.2, 4.3;
      2. the comparison of elements uses the identity of component_paths_3.md: 3.3;
      3. the interface of `PathResolution` is the interface of Step 10;
      4. no rank log code, no data file code and no pytest.
