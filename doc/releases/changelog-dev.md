# Release 0.16.0 (development release)

.. note::

    This Catalyst release is compatible with the open-beta release of PennyLane2
    (``pennylane2==2.0.0b1``). For the accompanying changes in PennyLane2, see the `PennyLane2
    release notes <https://docs.pennylane.ai/en/latest/development/release_notes.html>`__.

    Installing the open-beta version of PennyLane2 can be done in your Python environment with:

    .. code-block:: bash

        $ pip install --pre pennylane2

    This automatically installs Catalyst and PennyLane-Lightning.

<h3>New features since last release</h3>

* The new `estimate-transform-sequence` pass estimates the resources of a program after each pass
  of its transform sequence, without running the passes. It analyzes the program once, projects
  each `graph-decomposition` onto the resources of the level before it as `resource-estimate`
  does, and replaces every other pass by the resource effect that it registers in
  `ResourceEffectRegistry`. A resource effect rewrites the operations by operator
  specialization, so a decomposition can come after any pass: the specializations that the
  effects add are decomposed with the rules of the module, the rule library or rules traced on
  demand, as `graph-decomposition` would. A pass without a resource effect is assumed not to
  change the resources, with a warning, and its level is marked as an `unknown_pass`; with
  `allow-unknown-passes=false`, it is an error instead. The `estimate-transform-stage` pipeline
  runs it in place of `apply-transform-sequence`.
  [(#3518)](https://github.com/PennyLaneAI/catalyst/pull/3518)

* The `to-ppr`, `ppr-to-ppm`, `combine-global-phases` and `gridsynth` passes declare their resource
  effects, so `estimate-transform-sequence` estimates the resources after them. `to-ppr` turns
  rotations into arbitrary-angle PPRs, since their angles are not known, `ppr-to-ppm` is supported
  with `decompose-method=pauli-corrected` and without `avoid-y-measure`, and `gridsynth` gives the
  expected gates of its decomposition loops.
  [(#3520)](https://github.com/PennyLaneAI/catalyst/pull/3520)

* PennyLane2 uses Catalyst and program capture (`capture=True`) by default. Features that were
  previously only available with `capture=True` are now available by default.
  [(#3414)](https://github.com/PennyLaneAI/catalyst/pull/3414)

  Prefer PennyLane2 APIs over the Catalyst-specific ones. For example:
  - use :func:`~pennylane2.qjit` instead of `catalyst.qjit`
  - use :func:`~pennylane2.cond`, :func:`~pennylane2.for_loop` and :func:`~pennylane2.while_loop`
    instead of `catalyst.cond`, `catalyst.for_loop` and `catalyst.while_loop`
  - use :func:`~pennylane2.adjoint` and :func:`~pennylane2.ctrl` instead of `catalyst.adjoint` and
    `catalyst.ctrl`
  - use :func:`~pennylane2.measure` instead of `catalyst.measure`
  - use `qp.transform(pass_name="some_pass")` instead of `catalyst.passes.some_pass`

  The legacy Catalyst frontend is still available with `@qjit(capture=False)`, but it is no longer
  actively developed or maintained, and may be removed in a future release.

* Many PennyLane subroutines were fundamentally incompatible with Catalyst, necessitating a
  re-architecture of quantum operators for extensible support. With this release, the new
  `pennylane2.core.Operator` class accomplishes exactly this, making PennyLane2 operators fully
  compatible with Catalyst.
  [(#2979)](https://github.com/PennyLaneAI/catalyst/pull/2979)
  [(#2969)](https://github.com/PennyLaneAI/catalyst/pull/2969)
  [(#2980)](https://github.com/PennyLaneAI/catalyst/pull/2980)
  [(#2981)](https://github.com/PennyLaneAI/catalyst/pull/2981)
  [(#2990)](https://github.com/PennyLaneAI/catalyst/pull/2990)
  [(#2993)](https://github.com/PennyLaneAI/catalyst/pull/2993)
  [(#2998)](https://github.com/PennyLaneAI/catalyst/pull/2998)
  [(#3075)](https://github.com/PennyLaneAI/catalyst/pull/3075)
  [(#3109)](https://github.com/PennyLaneAI/catalyst/pull/3109)
  [(#3162)](https://github.com/PennyLaneAI/catalyst/pull/3162)
  [(#3245)](https://github.com/PennyLaneAI/catalyst/pull/3245)
  [(#3430)](https://github.com/PennyLaneAI/catalyst/pull/3430)

  The frontend no longer decomposes or flattens `Operator` instances. Each one is lowered to a
  single generic `qref.operator` op, which `convert-to-value-semantics` turns into
  `quantum.operator`. Mid-circuit measurements such as :func:`~pennylane2.pauli_measure` are lowered
  the same way, to `qref.measurement` and `quantum.measurement`. Each `Operator` subclass assigns
  every constructor argument to one of the categories below, and that category decides which field
  of the op the argument is lowered to:

  - `wire_argnames`: the wires the operator acts on. An operator can have several wire arguments,
    such as target wires and work wires. They become qubit operands (`qubits(...)`); for a dynamic
    number of wires they become a register with `indices(...)` tensors instead. The `qubit_map`
    attribute maps each argument name to its operand positions.
  - `dynamic_argnames`: scalars and arrays whose values need not be known at compile time, such as
    angles or state coefficients. They become `params` SSA operands, and the `param_map` attribute
    maps each argument name to its operand positions.
  - `compilable_argnames`: static values that can be represented in MLIR, such as numbers, strings,
    and lists, tuples or dictionaries of these. They are stored in the `static_data` dictionary
    attribute, where passes can read them.
  - `static_argnames`: static values that cannot be represented in MLIR, such as arbitrary Python
    objects. They are hashed into the `UID` integer attribute.
  - `hybrid_argnames`: pytrees with dynamic leaves, such as operators passed as arguments. The
    pytree structure is hashed into the `UID`, and the dynamic leaves become `forward(...)`
    operands.

  For more details on creating operators in PennyLane2, consult
  :doc:`pennylane2:development/adding_operators`.

  For example, :class:`~pennylane2.SumOfSlatersPrep` has `coefficients` as a dynamic argument,
  `indices` as a compilable argument, and five wire arguments (`wires`, `enumeration_wires`,
  `identification_wires`, `qrom_work_wires` and `mcx_cache_wires`). :class:`~pennylane2.QSVT` takes
  other operators as input, so its `UA` and `projectors` arguments are hybrid:

  ```python
  import numpy as np

  coeffs = np.array([1, 1j, -1, 1]) / 2
  indices = (0, 3, 5, 6)

  @qp.qjit
  @qp.qnode(qp.device("lightning.qubit", wires=7))
  def circuit(x: float):
      qp.SumOfSlatersPrep(
          coeffs,
          wires=[0, 1, 2],
          indices=indices,
          enumeration_wires=[3, 4],
          qrom_work_wires=[5],
          mcx_cache_wires=[6],
      )

      block_encoding = qp.Hadamard(wires=0)
      projectors = [qp.PCPhase(x, dim=1, wires=0), qp.PCPhase(0.5, dim=1, wires=0)]
      qp.QSVT(block_encoding, projectors)

      qp.pauli_measure("XZ", wires=[0, 1])
      return qp.expval(qp.Z(0))
  ```

  The lowered program, in reference semantics (`circuit.mlir`), is:

  ```mlir
  func.func public @circuit(%arg0: tensor<4xcomplex<f64>>, %arg1: tensor<f64>)
      -> tensor<f64> attributes {...} {
    %cst = stablehlo.constant dense<5.000000e-01> : tensor<f64>
    ...
    %0 = qref.alloc( 7) : !qref.reg<7>
    %1 = qref.get %0[ 0] : !qref.reg<7> -> !qref.bit
    ...
    %7 = qref.get %0[ 6] : !qref.reg<7> -> !qref.bit
    qref.operator "SumOfSlatersPrep"(%arg0: tensor<4xcomplex<f64>>)
      qubits(%1, %2, %3, %4, %5, %6, %7)
      static_data = {indices = [0, 3, 5, 6]}
      param_map = {coefficients = [0]}
      qubit_map = {enumeration_wires = [3, 4], identification_wires = [], mcx_cache_wires = [6],
                   qrom_work_wires = [5], wires = [0, 1, 2]}
    %8 = qref.get %0[ 0] : !qref.reg<7> -> !qref.bit
    %9 = qref.get %0[ 0] : !qref.reg<7> -> !qref.bit
    %10 = qref.get %0[ 0] : !qref.reg<7> -> !qref.bit
    qref.operator "QSVT"() qubits(%8, %9, %10)
      UID(1122369414372265340) forward(%arg1: tensor<f64>, %cst: tensor<f64>)
      qubit_map = {UA = [0], projectors = [1, 2]}
    %11 = qref.get %0[ 0] : !qref.reg<7> -> !qref.bit
    %12 = qref.get %0[ 1] : !qref.reg<7> -> !qref.bit
    %13 = qref.measurement "PauliMeasure"() qubits(%11, %12)
      static_data = {pauli_word = "XZ", postselect = none} qubit_map = {wires = [0, 1]} : (i1)
    ...
  }
  ```

  These fields also make up the operator's specialization, a `#quantum.op_specialization`
  attribute, which the graph-decomposition pass uses to identify it (see the graph-decomposition
  entry below). Decomposition-rule functions carry the specialization of the operator they
  decompose in their `target_gate` attribute, and the specializations of the operators they
  produce, with their counts, in their `resources` attribute:

  ```mlir
  func.func private @__builtin_sparse_state_isometry(%arg0: !qref.reg<?>,
      %arg1: tensor<4xcomplex<f64>>, %arg2: tensor<7xi64>) attributes {
    ...,
    target_gate = #quantum.op_specialization<"SumOfSlatersPrep",
        params = [coefficients: tensor<4xcomplex<f64>>],
        wires = [enumeration_wires: 2, identification_wires: 0, mcx_cache_wires: 1,
                 qrom_work_wires: 1, wires: 3],
        static = {indices = [0, 3, 5, 6]}>}
  func.func private @__builtin_alternating_block_encodings(%arg0: !qref.reg<?>,
      %arg1: tensor<f64>, %arg2: tensor<f64>, %arg3: tensor<3xi64>) attributes {
    ...,
    resources = {operations = [
        [#quantum.op_specialization<"Hadamard", wires = [wires: 1]>, 1],
        [#quantum.op_specialization<"PCPhase", params = [phi: f64], wires = [wires: 1],
                                    static = {dim = 1 : i64}>, 2]]},
    target_gate = #quantum.op_specialization<"QSVT", wires = [UA: 1, projectors: 2],
                                             uid = 1122369414372265340>}
  ```

* The graph-based decomposition system has been greatly improved, in part thanks to the operator
  re-architecture in the previous changelog entry. In previous versions of Catalyst, graph-based
  decomposition was occurring at trace-time with the `DecompRuleInterpreter` (a JAXPR-based
  transformation). The `DecompRuleInterpreter` has been removed, and full support in the compiler is
  now available.
  [(#3408)](https://github.com/PennyLaneAI/catalyst/pull/3408)

  - :func:`~pennylane2.decompose` is now an alias for :func:`~.passes.graph_decomposition`. Multiple
    :func:`~pennylane2.decompose` transforms are also supported. Additionally, the ``fixed_decomps``
    argument now accepts strings referring to the names of existing decomposition rules.
    [(#3290)](https://github.com/PennyLaneAI/catalyst/pull/3290)
    [(#3317)](https://github.com/PennyLaneAI/catalyst/pull/3317)

  - :func:`~pennylane2.decompose` and `catalyst.passes.graph_decomposition` now take an
    `exclude_decomps` argument instead of `alt_decomps`. Code that uses `alt_decomps` must be
    updated. Instead of listing extra rules to add, `exclude_decomps` maps operator names to lists
    of rule names that the solver must not choose, giving finer control over the result. Excluded
    rules are still lowered by the frontend and remain available to subsequent passes. Under the
    hood, the `graph-decomposition` pass replaces its `alt-decomps` option with `exclude-decomps`.
    [(#3450)](https://github.com/PennyLaneAI/catalyst/pull/3450)

    For example, the circuit below would decompose :class:`~pennylane2.CRX` via its `to_rx_cz` rule
    by default (rule names can be listed by `[rule.name for rule in qp.list_decomps(qp.CRX)]`).
    Excluding that rule makes it choose the next-cheapest one:

    ```python
    gate_set = {"RX", "RY", "RZ", "CNOT", "CZ"}

    @qp.qjit
    @qp.transforms.decompose(gate_set=gate_set, exclude_decomps={"CRX": ["to_rx_cz"]})
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit(x: float):
        qp.CRX(x, wires=[0, 1])
        return qp.expval(qp.Z(1))
    ```

    ```pycon
    >>> qp.analyze(circuit)(0.5).resources.quantum_operations
    {'CNOT': 2, 'RY': 2, 'RZ': 2}
    ```

    Without `exclude_decomps`, the result is `{'CZ': 2, 'RX': 2}`.

  - Any gate or subroutine in a circuit can now be decomposed with graph-based decomposition. This
    includes subroutines and gates with static data, like :class:`~pennylane2.PauliRot`. This is
    enabled by a new `DecomposableGate` op interface: any operation that implements it can be
    registered with and decomposed by the graph-based system, and can use decomposition rules
    defined in Python in PennyLane2.
    [(#2983)](https://github.com/PennyLaneAI/catalyst/pull/2983)
    [(#3022)](https://github.com/PennyLaneAI/catalyst/pull/3022)
    [(#3161)](https://github.com/PennyLaneAI/catalyst/pull/3161)

  - Decomposition rules are now matched to the exact variant of an operator they apply to, including
    its number of wires and its static data, so the solver no longer picks a rule that only works
    for a different variant (e.g., ``PauliRot`` instances with different Pauli words are treated
    differently, as they should). This is due to the graph solver identifying operators solely by
    their `graphOpId`.
    [(#3039)](https://github.com/PennyLaneAI/catalyst/pull/3039)
    [(#3046)](https://github.com/PennyLaneAI/catalyst/pull/3046)
    [(#3052)](https://github.com/PennyLaneAI/catalyst/pull/3052)
    [(#3053)](https://github.com/PennyLaneAI/catalyst/pull/3053)
    [(#3229)](https://github.com/PennyLaneAI/catalyst/pull/3229)
    [(#3251)](https://github.com/PennyLaneAI/catalyst/pull/3251)
    [(#3481)](https://github.com/PennyLaneAI/catalyst/pull/3481)

    The format of `graphOpId` is as follows:
    `op_name{dynamic_shape_dictionary}{wire_lens_dictionary}{static_data_dictionary}[UID]`.

    The types in the `dynamic_shape_dictionary` are written as MLIR-style type annotations, and the
    UID is a hash computed from the shapes, dtypes and pytree structures of any data on the operator
    that cannot be lowered to MLIR directly. Adjoint and controlled operators wrap the name, as in
    `Adjoint(MultiRZ){theta:[f64]}{wires:1}{}`, or `2C(Rot){0:[f64],1:[f64],2:[f64]}{wires:1}{}` for
    a `Rot` with two control wires.

    A node in the decomposition graph is completely identified by its `graphOpId`. For example,
    `PauliRot{theta:[f64]}{wires:1}{pauli_word = "X"}` and
    `PauliRot{theta:[f64]}{wires:2}{pauli_word = "XX"}` will have different decomposition rules
    because they have different `graphOpId`s.

  - The decomposition that the solver picks is now guaranteed to have the lowest total cost under
    the gate set weights provided in the :func:`~pennylane2.decompose` compilation pass, rules that
    form cycles (e.g., a rule for `A` that produces `B`, and a rule for `B` that produces `A`) are
    now handled properly instead of being ignored, and solving is about 5-10% faster.
    [(#3334)](https://github.com/PennyLaneAI/catalyst/pull/3334)

    The graph-solver now uses `Knuth's generalization of Dijkstra's algorithm for hypergraphs
    <https://www.sciencedirect.com/science/article/abs/pii/0020019077900023>`__. As a result, gate
    set weights must be non-negative.

  - Generally, a decomposition rule is supported in three ways:

    1. As a *precompiled* rule shipped with the Catalyst package directly. This speeds up
       compilation, since built-in rules don't need to be traced again for every program. Catalyst
       now generates this library from the abstract operator signatures in PennyLane2's
       `signature_registry`. Every registered signature is lowered, as well as any operations/rules
       reachable from these signatures, or their adjoint/control variants. Precompiled rules are
       loaded by the graph-decomposition pass alongside the program's own rules and, like any rule,
       can be excluded by name with `exclude_decomps`.
       [(#3057)](https://github.com/PennyLaneAI/catalyst/pull/3057)

    2. As a *trace-time* rule that is accounted for when tracing an operation. All rules reachable
       from that gate are injected at trace-time. Note that rules already available in the
       precompiled rule library above will not get re-traced. Along with this, several rules that
       previously failed now work: rules that call helper functions, rules whose applicability
       depends on static data (such as `mod` in :class:`~pennylane2.OutMultiplier`), and rules for
       operators that take other operators as input (such as :class:`~pennylane2.GQSP`).
       [(#3061)](https://github.com/PennyLaneAI/catalyst/pull/3061)
       [(#3160)](https://github.com/PennyLaneAI/catalyst/pull/3160)
       [(#3149)](https://github.com/PennyLaneAI/catalyst/pull/3149)
       [(#3169)](https://github.com/PennyLaneAI/catalyst/pull/3169)
       [(#3222)](https://github.com/PennyLaneAI/catalyst/pull/3222)
       [(#3237)](https://github.com/PennyLaneAI/catalyst/pull/3237)
       [(#3239)](https://github.com/PennyLaneAI/catalyst/pull/3239)
       [(#3243)](https://github.com/PennyLaneAI/catalyst/pull/3243)
       [(#3252)](https://github.com/PennyLaneAI/catalyst/pull/3252)
       [(#3261)](https://github.com/PennyLaneAI/catalyst/pull/3261)
       [(#3393)](https://github.com/PennyLaneAI/catalyst/pull/3393)
       [(#3416)](https://github.com/PennyLaneAI/catalyst/pull/3416)

       This pathway of rule injection can be opted out of via a new keyword argument on
       :func:`~pennylane2.qjit` named `collect_decomp_rules`. This kwarg controls whether or not to
       compile the decomposition rules during lower-time. Default value is `True`. If ``False``,
       only the circuit itself will be compiled (aka standard legacy behavior), which reduces
       compilation time for programs that don't use decomposition. If `True`, all the decomposition
       rules reachable from all gates in the circuit will be compiled. Arguments of
       :func:`~pennylane2.decompose` such as `fixed_decomps` may require
       `collect_decomp_rules=True`, unless the precompiled rules already cover every operator in the
       circuit. If `capture=False`, or `capture="global"` and `qp.capture.enabled() == False`, this
       argument will be ignored.

    3. As an *on-demand* rule that is accounted for when the decomposition compilation pass
       encounters a gate operation without an existing rule in the IR. It will compile rules from
       that gate with a newly launched Python subprocess on-demand.
       [(#2769)](https://github.com/PennyLaneAI/catalyst/pull/2769)

       This allows for gates with static data only known at compile-time to be decomposed using the
       decomposition rule defined in PennyLane2. For example, this includes `quantum.paulirot`, with
       Pauli words being the static data. Note that decomposition rules that dynamically allocate
       work wires are skipped (even when named in `fixed_decomps`), since `decompose-lowering`
       cannot handle them yet. The solver will choose a different rule for these operators, and a
       `RuleLoweringWarning` is emitted.

  - Programs that apply graph-based decomposition several times, such as by stacking multiple
    :func:`~pennylane2.decompose` transforms, now compile faster. The decomposition compilation pass
    no longer clones, removes and re-inserts user rules each time it runs.
    [(#2977)](https://github.com/PennyLaneAI/catalyst/pull/2977)

  - Applying decomposition rules is now much faster for large circuits, and works in more cases.
    [(#2973)](https://github.com/PennyLaneAI/catalyst/pull/2973)
    [(#2836)](https://github.com/PennyLaneAI/catalyst/pull/2836)
    [(#2855)](https://github.com/PennyLaneAI/catalyst/pull/2855)
    [(#3156)](https://github.com/PennyLaneAI/catalyst/pull/3156)
    [(#3158)](https://github.com/PennyLaneAI/catalyst/pull/3158)
    [(#3206)](https://github.com/PennyLaneAI/catalyst/pull/3206)
    [(#3224)](https://github.com/PennyLaneAI/catalyst/pull/3224)
    [(#3232)](https://github.com/PennyLaneAI/catalyst/pull/3232)
    [(#3285)](https://github.com/PennyLaneAI/catalyst/pull/3285)
    [(#3292)](https://github.com/PennyLaneAI/catalyst/pull/3292)
    [(#2893)](https://github.com/PennyLaneAI/catalyst/pull/2893)
    [(#3040)](https://github.com/PennyLaneAI/catalyst/pull/3040)
    [(#2861)](https://github.com/PennyLaneAI/catalyst/pull/2861)

    1. Any gate that implements the `DecomposableGate` interface can now be decomposed, instead of
    only a fixed set of gate types. This includes :class:`~pennylane2.PauliRot`.

    2. Compilation is much faster for large circuits. Decomposed gates are now replaced with calls
    to the rule functions instead of copies of the rule bodies, which keeps the program small, and
    the pass no longer runs `inline`, `cse` and `canonicalize`. To inline the rule bodies instead,
    set the new `inline-rule-body` option to true on `--decompose-lowering` or
    `--graph-decomposition`. Inlining is now deterministic, unlike the upstream MLIR `inline` pass
    it replaces.

    3. Decomposition is also faster for large circuits because the pass no longer traces each qubit
    back through the program to find which wire it belongs to. As a result, decomposition rule
    functions now always receive their target qubits before their control qubits.

    4. Gates inside control flow (such as :func:`~pennylane2.for_loop`) that act on qubits from
    outside the loop can now be decomposed.

    5. Gates can now be decomposed when their qubits were taken from the register at different
    points in the program. For example, a two-qubit gate where one qubit was used by an earlier gate
    and the other was not.

    6. Gates whose decomposition is empty are now removed from the circuit.

    7. Several decomposition passes can now be applied in a row, such as by stacking
    :func:`~pennylane2.decompose` transforms, because decomposition rules stay available after each
    pass. Unused rules are removed at the end of the `QuantumCompilationStage` by `symbol-dce`.

    8. The graph-decomposition pass now applies the exact rules its solver chose, using the new
    `target-rules` option of `--decompose-lowering`, which applies a selection of the available
    rules.

    9. Decomposition rules generated by other compiler passes, which may not take the quantum
    register as their first argument, are now supported.

    For developers, running the `--decompose-lowering` pass with `ENABLE_DIAGNOSTICS=ON` now reports
    how long each stage of graph-based decomposition takes.

  - Compiling with graph-based decomposition no longer prints a `RuleLoweringWarning` for every
    decomposition rule that cannot be lowered; these warnings are now silenced by default. If a
    decomposition is not what you expect, set `CATALYST_SILENCE_RULE_LOWERING_WARNINGS=0` to show
    them: rules that cannot be lowered are dropped from the graph-decomposition system without
    raising an error, and these warnings say which ones.
    [(#3190)](https://github.com/PennyLaneAI/catalyst/pull/3190)

  - The graph-based decomposition system now fully supports **adjoint operators**.
    [(#3120)](https://github.com/PennyLaneAI/catalyst/pull/3120)
    [(#3115)](https://github.com/PennyLaneAI/catalyst/pull/3115)
    [(#3204)](https://github.com/PennyLaneAI/catalyst/pull/3204)

    For a target gate set, `Adjoint(Op)` is reached through any of three pathways:
      1. Rules registered on the base `Op`,
      2. Rules registered directly for `Adjoint(Op)`, and
      3. Rules *synthesized by distribution* (`decompose(Adjoint(Op)) = adjoint(decompose(Op))`).

    Pathway 2 now also covers the rules PennyLane2 registers with the *symbolic* operator's
    arguments, i.e. `rule(base)` rather than the base op's `(*params, wires)`. This is how
    `self_adjoint`, `adjoint_rotation` and other symbolic rules are written, so `Adjoint(H)`,
    `Adjoint(X)`, `Adjoint(RZ)`, `Adjoint(Rot)`, etc., now decompose straight back to their base
    operator instead of falling through to the (much longer) distributed rules, or failing to solve
    at all when the base op is the only member of the target `gate_set`.

  - The graph-based decomposition system now fully supports **controlled operators**, including
    single-control (`1C(Op)`), multiple-controls (`<n>C(Op)`), and their composition with `adjoint`.
    [(#3129)](https://github.com/PennyLaneAI/catalyst/pull/3129)
    [(#3127)](https://github.com/PennyLaneAI/catalyst/pull/3127)
    [(#3213)](https://github.com/PennyLaneAI/catalyst/pull/3213)
    [(#3248)](https://github.com/PennyLaneAI/catalyst/pull/3248)
    [(#3307)](https://github.com/PennyLaneAI/catalyst/pull/3307)
    [(#3365)](https://github.com/PennyLaneAI/catalyst/pull/3365)
    [(#3382)](https://github.com/PennyLaneAI/catalyst/pull/3382)
    [(#3421)](https://github.com/PennyLaneAI/catalyst/pull/3421)

    Because their actions commute, `ctrl(adjoint(Op))` and `adjoint(ctrl(Op))` collapse to a single
    node.

    For a target gate set, `<n>C(Op)` is reached through:
      1. Rules registered directly for `C(Op)` (PennyLane2 names a controlled operator `C(Op)`
        whatever its control register size is), and
      2. Rules *synthesized by distribution* (`decompose(C(Op)) = ctrl(decompose(Op))`), controlling
        each produced gate with the same control count.

    To keep a controlled operator in the output, add `C(Op)` to `gate_set`; this matches `Op` with
    any number of controls. Adding `Op` alone does not cover its controlled versions, so those are
    decomposed. In resource reports, a specific number of controls is written `<n>C(Op)`, such as
    `1C(Op)` or `2C(Op)`.

    What this means in practice:

    + Controlled operators can now be decomposed all the way down to your target gate set, using the
      rules PennyLane2 registers for controlled operators (for example, `C(Hadamard) -> CH` and
      `2C(Hadamard) -> H, RY, Toffoli`). These rules are prepared when the program is traced,
      instead of only on-demand during compilation.
    + Rules that produce multi-controlled gates, or gates with both controls and adjoints (such as
      `C(Adjoint(X))`), are now resolved instead of being rejected or left undecomposed. When an
      operator appears with a different number of controls, rules are only prepared for the counts
      that are still missing.
    + Rules that wrap part of their body in a controlled region are supported. The compiler repeats
      `decompose-lowering`, `ctrl-lowering` and `adjoint-lowering` until no controlled or adjoint
      regions are left.

    To help facilitate these changes, a new `quantum.ctrl` region op and a `ctrl-lowering` pass were
    added to the Quantum Dialect. Programs can now express an entire controlled quantum region, as
    opposed to individual operations. The `ctrl-lowering` pass distributes the control wires and
    control values from the `quantum.ctrl` operation onto the individual gate operations inside the
    region.
    [(#3089)](https://github.com/PennyLaneAI/catalyst/pull/3089)
    [(#3090)](https://github.com/PennyLaneAI/catalyst/pull/3090)
    [(#3096)](https://github.com/PennyLaneAI/catalyst/pull/3096)
    [(#3116)](https://github.com/PennyLaneAI/catalyst/pull/3116)
    [(#3127)](https://github.com/PennyLaneAI/catalyst/pull/3127)
    [(#3131)](https://github.com/PennyLaneAI/catalyst/pull/3131)
    [(#3227)](https://github.com/PennyLaneAI/catalyst/pull/3227)
    [(#3401)](https://github.com/PennyLaneAI/catalyst/pull/3401)

  - Decomposition to the device's gate set is now applied by default.
    [(#3275)](https://github.com/PennyLaneAI/catalyst/pull/3275)

    Note that this may introduce performance slowdowns or failures with cases that are not yet
    supported by the decomposition pass. In the event of issues, this can be turned off with
    `skip_preprocess=True` being passed to `qjit`.

    For example, `lightning.qubit` does not execute :class:`~pennylane2.QFT` natively, so it is
    automatically decomposed via the graph-based system into its supported gates:

    ```python
    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=3))
    def circuit():
        qp.QFT(wires=[0, 1, 2])
        return qp.expval(qp.Z(0))
    ```

    ```pycon
    >>> qp.analyze(circuit, level="user")().resources.quantum_operations
    {'QFT': 1}
    >>> qp.analyze(circuit, level="device")().resources.quantum_operations
    {'ControlledPhaseShift': 3, 'Hadamard': 3, 'SWAP': 1}
    ```

    With `skip_preprocess=True`, the `QFT` is left in the program, and compiling it for execution
    fails because the device has no `QFT` instruction.

* The :func:`~.gridsynth` pass has a new `method` option with two randomized methods from
  [arXiv:2203.10064](https://arxiv.org/abs/2203.10064). `method="mixed"` (Section 3.4) randomly
  applies an under- or an over-rotating Clifford+T sequence to each rotation, with probabilities
  that cancel their coherent errors and leave a smaller incoherent error. This roughly halves the
  T-count compared to `method="deterministic"` (the default) at the same accuracy of the channel
  averaged over executions. `method="mixed-fallback"` (Section 3.5) roughly halves the T-count
  again, at the cost of one temporary auxiliary qubit and a mid-circuit measurement per rotation.
  [(#3314)](https://github.com/PennyLaneAI/catalyst/pull/3314)
  [(#3327)](https://github.com/PennyLaneAI/catalyst/pull/3327)
  [(#3579)](https://github.com/PennyLaneAI/catalyst/pull/3579)

  ```python
  @qp.qjit
  @qp.transforms.gridsynth(epsilon=1e-6, method="mixed")
  @qp.qnode(qp.device("lightning.qubit", wires=1))
  def circuit(x: float):
      qp.Hadamard(0)
      qp.RZ(x, wires=0)
      return qp.expval(qp.X(0))
  ```

  Each execution samples a sequence, so results can differ around the exact value
  `cos(0.3) = 0.95534`:

  ```pycon
  >>> circuit(0.3)
  Array(0.95551714, dtype=float64)
  >>> circuit(0.3)
  Array(0.95507396, dtype=float64)
  ```

* Magic ``T`` states can now be dynamically prepared using ``qp.allocate(1, state="magic-T")`` and
  ``qp.allocate(1, state="magic-T-adj")``, which makes it easier to compile FTQC-style routines that
  need T-state auxiliary wires on the fly.
  [(#3029)](https://github.com/PennyLaneAI/catalyst/pull/3029)

  For example, the circuit below applies a `T` gate to wire 0 by gate teleportation: it consumes a
  magic state, measures it, and applies an `S` correction when the measurement result is `1`.

  ```python
  @qp.qjit
  @qp.qnode(qp.device("lightning.qubit", wires=1))
  def circuit():
      qp.Hadamard(0)
      with qp.allocate(1, state="magic-T") as magic:
          qp.CNOT([0, magic[0]])
          m = qp.measure(magic[0])
          qp.cond(m)(qp.S)(0)
      return qp.expval(qp.X(0))
  ```

  ```pycon
  >>> circuit()  # same as qp.Hadamard(0); qp.T(0)
  Array(0.70710678, dtype=float64)
  ```

* Backline can now drive more FPGA hardware, speaks the CUDA-Q realtime RPC format, and can run
  ONNX models as coprocessor functions.

  - Backline can drive a VPK120 whose FPGA carries NVIDIA's Holoscan Sensor Bridge (HSB), through
    the new `hsb_hwhs` controller backend. Its coprocessors stay `cpu_verbs` and `gpu_verbs`, set
    to face HSB with `peer=hsb`.
    [(#3466)](https://github.com/PennyLaneAI/catalyst/pull/3466)

    Facing the HSB board, a `gpu_verbs` kernel on an NVIDIA GPU sends each reply itself through
    the NIC's BlueFlame register. `gpu_send=0` in the coprocessor's config leaves the replies to
    the host. On a GPU that shares host memory, such as a GH200, the NIC writes HSB's requests
    into the kernel's ring with relaxed ordering. With relaxed ordering enabled on the NIC, they
    reach GPU memory sooner.
    [(#3532)](https://github.com/PennyLaneAI/catalyst/pull/3532)
    [(#3533)](https://github.com/PennyLaneAI/catalyst/pull/3533)

  - Backline can drive a VPK120 whose FPGA carries ETH Zurich's BALBOA RoCE v2 stack, through
    the new `balboa_hwhs` controller backend. Its coprocessors face BALBOA with `peer=balboa`.
    [(#3469)](https://github.com/PennyLaneAI/catalyst/pull/3469)

  - Backline speaks cudaq-realtime's RPC format, CUQR, on `cpu_verbs`, `gpu_verbs` and the
    `hsb_hwhs` controller, which writes CUQR requests the way an NVQLink FPGA does.
    `frame=cuqr` in a node's backend config selects it.
    [(#3392)](https://github.com/PennyLaneAI/catalyst/pull/3392)
    [(#3531)](https://github.com/PennyLaneAI/catalyst/pull/3531)

  - A new coprocessor function called `catalyst_onnx_coprocessor` runs an ONNX model on the CPU or a
    GPU through onnxruntime, and is built with the transport runtime. PennyLane2's
    :func:`~pennylane2.backline.onnx_decoder` creates it for a model.
    [(#3282)](https://github.com/PennyLaneAI/catalyst/pull/3282)

    ```pycon
    >>> fn = qp.backline.onnx_decoder("predecoder.onnx")
    >>> fn.name
    'catalyst_onnx_coprocessor'
    >>> dev = qp.Backline(
    ...     controller=qp.Controller(),
    ...     coprocessors=[qp.Coprocessor(hardware="gpu", coprocessor_fn=fn)],
    ...     transport="memcpy",
    ... )
    ```

  - The memcpy GPU coprocessor can now run a host coprocessor function once per message, for a model
    launched from the host rather than as a persistent kernel. The frontend selects this mode for a
    function marked `per_message`.
    [(#3282)](https://github.com/PennyLaneAI/catalyst/pull/3282)

  - Coprocessor functions can now be configured. A function whose library exports `<symbol>_info`
    receives its `config` and the message sizes in an `init` hook before its first message (see
    `CatalystCoprocessorFnInfo` in `TransportABI.h`).
    [(#3282)](https://github.com/PennyLaneAI/catalyst/pull/3282)

* Readout error mitigation (REM) is now available via the new :func:`~.mitigate_with_rem`
  transform, introduced by Haiqu. It protects the circuit from measurement (readout) errors, where the measured bit differs from the real state of the qubit. This is done via classical result post-processing after measurement: two special calibration circuits run on the same device as the user circuit, and their execution results are used to create a confusion matrix for each qubit. The mitigated result is obtained by creating a transition matrix from per-qubit confusion matrices and applying it to the original noisy user circuit result. [(#2985)](https://github.com/PennyLaneAI/catalyst/pull/2985)

  For example, with readout noise channel simulated by `qrack.simulator` device from
  [PennyLane-Qrack](https://github.com/unitaryfoundation/pennylane-qrack), which flips each measured
  bit with probability `readout_noise_prob`:

  ```python
  import numpy as np
  import pennylane2 as qp
  from catalyst import qjit, mitigate_with_rem

  dev = qp.device("qrack.simulator", wires=2, readout_noise_prob=0.1)

  @qp.set_shots(1000)
  @qp.qnode(dev)
  def circuit(x):
      qp.RX(x, wires=0)
      qp.CNOT(wires=[0, 1])
      return qp.probs()

  def mitigated_circuit(x):
      return mitigate_with_rem(circuit)(x)
  ```

  The mitigated probabilities are much closer to the ideal noiseless bell state bitstring distribution:

  ```pycon
  >>> qjit(circuit)(np.pi / 2)
  Array([0.41, 0.09, 0.09, 0.41], dtype=float64)
  >>> qjit(mitigated_circuit)(np.pi / 2)
  Array([0.5, 0. , 0. , 0.5], dtype=float64)
  ```

  - The circuit must return a single :func:`~pennylane2.probs`, :func:`~pennylane2.counts` or
    :func:`~pennylane2.sample` measurement, on all device wires or a subset of them. Observables 
    are not supported. Mitigated values are floats and may be negative.

  - For :func:`~pennylane2.sample`, the result is a tuple `(bitstrings, counts)` of mitigated counts
    instead of individual samples. When `2**n` exceeds the number of shots, the linear system is
    restricted to the sampled bitstrings
    ([Nation et al.](https://doi.org/10.1103/PRXQuantum.2.040326)), so its size is bounded by the
    number of shots rather than growing exponentially with the number of qubits. This is an important optimization that allows this mitigation method to scale past the usual >20 qubit bottleneck.

  - The calibration can be run once and reused, as long as the readout noise of the device does
    not change: `return_calibration_matrices=True` returns the confusion matrices alongside the
    result, and passing them back through `calibration_matrices` skips the calibration circuits.

    ```python
    @qjit
    def calibrate(x):
        return mitigate_with_rem(circuit, return_calibration_matrices=True)(x)

    @qjit
    def mitigated_circuit(x, calibration_matrices):
        return mitigate_with_rem(circuit, calibration_matrices=calibration_matrices)(x)

    probs, calibration_matrices = calibrate(0.5)
    probs = mitigated_circuit(1.0, calibration_matrices)
    ```

  - Mitigated :func:`~pennylane2.probs` can be differentiated with :func:`~.grad` (with
    `qjit(capture=False)`), using `diff_method="parameter-shift"` on the QNode.

  In addition, a `mitigation.rem` operation has been added to the Mitigation dialect in the MLIR
  layer of Catalyst, which the `--lower-mitigation` pass lowers to the calibration circuits and the
  classical post-processing.

<h3>Improvements 🛠</h3>

* `resource-estimate` reports each chosen decomposition rule as a function of its own, called where
  the decomposed gate was, as in the program after `graph-decomposition`. Basis gates get their
  numbers of wires and params, and operations that are not decomposable ops, such as mid-circuit
  measurements, are kept.
  [(#3518)](https://github.com/PennyLaneAI/catalyst/pull/3518)

* `resource-analysis` and `estimate-transform-sequence` can also report the operations by operator
  specialization, under `quantum_operations_detailed`, with the `detailed-operations` option.
  [(#3518)](https://github.com/PennyLaneAI/catalyst/pull/3518)

* Device plugins can now ship their own runtime libraries without adding them to Catalyst. A
  device declares them with an optional `get_runtime_artifacts` method, and the compiler links them
  into the compiled program. If a runtime library cannot be found when linking, the error now says
  which file is missing.
  [(#3303)](https://github.com/PennyLaneAI/catalyst/pull/3303)

* When `qjit` is applied directly to a QNode, arguments marked with `static_argnums` or
  `static_argnames` are now also static inside the QNode. They reach the circuit as concrete
  Python values, so ordinary Python control flow on them, such as `if c == 0:`, works.
  [(#3544)](https://github.com/PennyLaneAI/catalyst/pull/3544)

  ```python
  @qp.qjit(static_argnames="c")
  @qp.qnode(qp.device("lightning.qubit", wires=1))
  def circuit(x: float, c: int):
      if c == 0:
          qp.RX(x, 0)
      else:
          qp.RY(x, 0)
      return qp.expval(qp.Z(0))
  ```

  ```pycon
  >>> qp.analyze(circuit)(0.5, 1).resources.quantum_operations
  {'RY': 1}
  ```

* Transforms can now be directly applied to a `QJIT`'d workflow. A new `QJIT` will be produced with
  the transform applied to the `QJIT`'s body.
  [(#3397)](https://github.com/PennyLaneAI/catalyst/pull/3397)

  ```python
  @qp.qjit
  @qp.qnode(qp.device("lightning.qubit", wires=1))
  def circuit(x: float):
      qp.Hadamard(0)
      qp.Hadamard(0)
      qp.RX(x, 0)
      return qp.expval(qp.Z(0))

  optimized = qp.transforms.cancel_inverses(circuit)
  ```

  ```pycon
  >>> qp.analyze(circuit)(0.5).resources.quantum_operations
  {'Hadamard': 2, 'RX': 1}
  >>> qp.analyze(optimized)(0.5).resources.quantum_operations
  {'RX': 1}
  ```

* The ``target`` argument of :func:`~pennylane2.qjit` now accepts ``"mlir_opt"``, which stops the
  ahead-of-time compilation after running the MLIR passes, without translating the program to
  LLVM IR. This lets you inspect the optimized MLIR without waiting for LLVM code generation.
  Calling the function still compiles it to a shared library.
  [(#3391)](https://github.com/PennyLaneAI/catalyst/pull/3391)

  ```python
  @qp.qjit(target="mlir_opt")
  @qp.qnode(qp.device("lightning.qubit", wires=1))
  def circuit(x: float):
      qp.RX(x, 0)
      return qp.expval(qp.Z(0))
  ```

  ```pycon
  >>> print(circuit.mlir_opt)
  module @circuit {
    llvm.func @__catalyst__rt__finalize()
    llvm.func @__catalyst__rt__initialize(!llvm.ptr)
    ...
  ```

* :func:`~pennylane2.qjit` now accepts an ``enable_aot_compilation`` argument. Setting it
  to ``False`` stops ``qjit`` from compiling ahead of time when the function is created, so
  compilation happens on the first call of the function instead. This is useful when benchmarking
  compilation.
  [(#3339)](https://github.com/PennyLaneAI/catalyst/pull/3339)

* `QJIT.aot_compile` now accepts function arguments, so functions without type hints
  can be compiled ahead of time.
  [(#3369)](https://github.com/PennyLaneAI/catalyst/pull/3369)

  ```python
  import jax
  import jax.numpy as jnp

  @qp.qjit
  def f(x):
      return x * 2

  f.aot_compile(jax.ShapeDtypeStruct((3,), jnp.float64))
  f(jnp.array([1.0, 2.0, 3.0]))  # no compilation
  ```

* Calling `QJIT.aot_compile` explicitly now raises any compilation error, instead of silently
  logging it. Errors in the automatic ahead-of-time compilation from type hints, when the `QJIT`
  object is created, are still only logged, and are raised when the function is called.
  [(#3100)](https://github.com/PennyLaneAI/catalyst/pull/3100)
  [(#3194)](https://github.com/PennyLaneAI/catalyst/pull/3194)
  [(#3390)](https://github.com/PennyLaneAI/catalyst/pull/3390)

* `pennylane2.typing.AbstractArray` and `pennylane2.wires.AbstractWires` can now be used as type
  hints for ahead-of-time compilation, and as arguments to :func:`~pennylane2.analyze`. This lets
  you compile a function or estimate its resources knowing only the shapes and types of its inputs,
  not their values.
  [(#2953)](https://github.com/PennyLaneAI/catalyst/pull/2953)

* Ahead-of-time compilation with `qjit` can now stop at any of the main internal compiler stages,
  in addition to the frontend-controlled stages (`target="jaxpr"|"mlir"|"binary"`).
  The `"llvmir"` target now correctly stops after LLVM IR is first generated from the MLIR, and
  two new targets (`"llvmir_opt"` and `"object"`) provide additional control over the LLVM-based
  stages.
  [(#3406)](https://github.com/PennyLaneAI/catalyst/pull/3406)

* A new `user-transform-stage` pipeline runs the quantum compilation stage only up to and including
  `apply-transform-sequence`, where the user transforms are applied. Tools that only need the
  program after the user's transforms, such as resource analysis, can use it to skip the passes
  that follow.
  [(#3345)](https://github.com/PennyLaneAI/catalyst/pull/3345)

* The Catalyst CLI interface has been reworked for consistency and flexibility.
  [(#3403)](https://github.com/PennyLaneAI/catalyst/pull/3403)

  - The `--keep-intermediate` flag no longer affects whether IR is produced in the final output
    (it continues to affect intermediate outputs). This means it is no longer required in order
    to use the `-o` flag for IR.
  - Exactly one 'final' output is produced per invocation, either object code or IR, but not both.
  - `-o` is the unified way to set the location of the final output, regardless of whether it's
    object code or IR. The default is stdout for IR and `<module-name>.o` for object code.
    Stdout (i.e. `-o -`) is rejected when the output is object code.

* The `catalyst` and `quantum-opt` compiler tools now direct crash reports to the Catalyst GitHub
  issue page. The message uses bold red text and a bold yellow URL when stderr supports color.
  [(#3540)](https://github.com/PennyLaneAI/catalyst/pull/3540)

* Warnings and diagnostics emitted by successful Catalyst compiler subprocesses are now forwarded to
  Python callers instead of being silently discarded. LLVM diagnostic colors are preserved in
  interactive terminals.
  [(#3080)](https://github.com/PennyLaneAI/catalyst/pull/3080)

* (only works with `capture=False`) The `local-random` unitary folding option for
  :func:`~.mitigate_with_zne` is available, reproducing Mitiq's ``fold_gates_at_random``: every gate
  is folded ``floor((scale_factor-1)/2)`` times, then a random subset is folded once more (without
  replacement) to reach ``scale_factor * n`` gates. Non-integer scale factors are now also accepted
  for `local-random`. The `mitigation.zne` operation's `numFolds` operand is now always a
  floating-point tensor; the integer folding methods require integral values and convert the count
  internally.
  [(#2956)](https://github.com/PennyLaneAI/catalyst/pull/2956)

  ```python
  from catalyst import mitigate_with_zne

  dev = qp.device("lightning.qubit", wires=2)

  @qp.qnode(dev)
  def circuit(x):
      qp.Hadamard(wires=0)
      qp.CNOT(wires=[0, 1])
      qp.RX(x, wires=1)
      return qp.expval(qp.Z(0) @ qp.Z(1))

  @qp.qjit(capture=False, seed=42)
  def mitigated_circuit(x):
      return mitigate_with_zne(
          circuit, scale_factors=[1, 1.5, 2, 2.5], folding="local-random"
      )(x)
  ```

  Which gates receive the extra fold is chosen at random at run time; setting `seed` in `qjit`
  makes the choice reproducible. On a noiseless simulator every fold cancels out, so the
  mitigated result matches the unmitigated one:

  ```pycon
  >>> mitigated_circuit(0.4)
  Array(0.92106099, dtype=float64)
  >>> circuit(0.4)
  0.921060994002885
  ```

* Operators that take several operators acting on the same wires as input can now be compiled with
  `qjit`. For example, :class:`~pennylane2.QSVT` with its block encoding and projectors on the same
  wires.
  [(#3470)](https://github.com/PennyLaneAI/catalyst/pull/3470)

* Branches of :func:`~pennylane2.cond` can now return arrays whose shape is only known at run time:
  [(#2740)](https://github.com/PennyLaneAI/catalyst/pull/2740)

  ```python
  import jax.numpy as jnp

  @qp.qjit
  def f(n: int, flag: bool):
      @qp.cond(flag)
      def g():
          return jnp.ones(n)

      @g.otherwise
      def g():
          return jnp.zeros(n)

      return g()
  ```

  ```pycon
  >>> f(3, True)
  Array([1., 1., 1.], dtype=float64)
  >>> f(5, False)
  Array([0., 0., 0., 0., 0.], dtype=float64)
  ```

* AutoGraph now skips more library packages that are commonly used in Catalyst programs, so it
  only converts user code. This avoids tracing errors caused by AutoGraph accidentally
  converting library code.
  [(#2891)](https://github.com/PennyLaneAI/catalyst/pull/2891)

* Global toggles, ``compile_without_static_conditionals`` and ``compile_without_static_loops`` have
  been added to control the capture behavior for ``catalyst``/``pennylane2`` ``cond`` and
  ``for_loop`` instructions. Setting the toggle to ``True`` will automatically remove the respective
  construct from the captured program (i.e., evaluate it in Python) whenever the predicate or bounds
  are static.
  [(#2912)](https://github.com/PennyLaneAI/catalyst/pull/2912)

  For example, consider the following circuit with a statically defined `for` loop bound.

  ```python
  import pennylane2 as qp
  import catalyst

  catalyst.compile_without_static_loops = True

  @qp.qjit(capture=False)
  @qp.qnode(qp.device("lightning.qubit", wires=2))
  def f():
      @qp.for_loop(0, 2)
      def loop(i):
          qp.H(i)
      loop()
      return qp.state()
  ```

  Using the `catalyst.compile_without_static_loops` toggle, Catalyst will evaluate
  the `for_loop` in Python, which unrolls the `for_loop`. This can be verified by printing
  the `jaxpr` representation of the circuit.

  ```pycon
  >>> print(f.jaxpr)
  ...
            b:AbstractQreg() = qalloc 2:i64[]
            c:AbstractQbit() = qextract b 0:i64[]
            d:AbstractQbit() = qinst[
              adjoint=False
              ctrl_len=0
              op=Hadamard
              params_len=0
              pcphase_dim=None
              qubits_len=1
            ] c
            e:AbstractQbit() = qextract b 1:i64[]
            f:AbstractQbit() = qinst[
              adjoint=False
              ctrl_len=0
              op=Hadamard
              params_len=0
              pcphase_dim=None
              qubits_len=1
            ] e
  ...
  ```

* Transforms from pass plugins can now be used. The plugin must
  have an entry point for `catalyst.passes_resolution`, provide a `name2pass` in its
  namespace, and provide the package name via
  `pennylane2.transform(pass_name=f"{package_name}.{pass_name}")`.
  [(#3316)](https://github.com/PennyLaneAI/catalyst/pull/3316)

* Wires allocated dynamically with :func:`~pennylane2.allocate` can now be used inside
  :func:`~pennylane2.adjoint`.
  [(#2720)](https://github.com/PennyLaneAI/catalyst/pull/2720)

  For example, the function below applies `RZ(x, wires=0)` rotation through an auxiliary wire that
  it allocates and releases:

  ```python
  def phase_via_aux(x):
      with qp.allocate(1) as aux:
          qp.CNOT([0, aux[0]])
          qp.RZ(x, aux[0])
          qp.CNOT([0, aux[0]])

  @qp.qjit
  @qp.qnode(qp.device("lightning.qubit", wires=1))
  def circuit(x: float):
      qp.Hadamard(0)
      qp.adjoint(phase_via_aux)(x)
      return qp.expval(qp.Y(0))
  ```

  ```pycon
  >>> circuit(0.5)  # -sin(0.5)
  Array(-0.47942554, dtype=float64)
  ```

* The `--adjoint-lowering` pass no longer turns statically bounded for loops into dynamically
  bounded ones. In this way, they remain analyzable by functionality like
  :func:`~pennylane2.analyze`.
  [(#2959)](https://github.com/PennyLaneAI/catalyst/pull/2959)

* :func:`~pennylane2.adjoint` can now be applied to code whose control flow (such as loops or
  conditionals) acts on several qubits or registers. The `--adjoint-lowering` pass previously
  assumed that such control flow took a single quantum register.
  [(#2868)](https://github.com/PennyLaneAI/catalyst/pull/2868)

* Adjoints of operators whose parameters are not floating-point values, such as a tensor of
  booleans, now compile when the parameter is defined outside the adjoint or at its top level.
  The `--adjoint-lowering` pass, which can only cache floating-point values, no longer caches
  parameters like these that are already available when the circuit is reversed.
  [(#3233)](https://github.com/PennyLaneAI/catalyst/pull/3233)

* The `CompileOptions` class for setting compilation options has a new `estimate_decomps=True`
  setting to prepare reachable decomposition rules for fast resource estimation using their
  registered resource counts, without tracing or compiling their implementations. PennyLane2's
  :func:`~pennylane2.estimate` function for resource estimation can use these rules even when their
  implementations cannot be compiled. This option requires `collect_decomp_rules=True`, and its
  default value is `False`.
  [(#3482)](https://github.com/PennyLaneAI/catalyst/pull/3482)

* :func:`~.passes.graph_decomposition` accepts a `verbose` keyword argument. When `True`, the pass
  prints the decomposition rule the solver chose for each operator, along with its cost and the
  resulting gate counts, to `stderr`. The output is only shown when `qjit` is also given
  `verbose=True`.
  [(#3250)](https://github.com/PennyLaneAI/catalyst/pull/3250)

  ```python
  from catalyst.passes import graph_decomposition

  @qp.qjit(verbose=True)
  @graph_decomposition(gate_set={"RX", "RY", "RZ", "CNOT", "CZ"}, verbose=True)
  @qp.qnode(qp.device("lightning.qubit", wires=2))
  def circuit(x: float):
      qp.CRX(x, wires=[0, 1])
      return qp.expval(qp.Z(1))
  ```

  Compiling `circuit` prints the solution for every operator the solver considered, including:

  ```
  Decomposition Solution:
    ...
    Operator: CRX{0:[f64]}{wires:2}{}
      Chosen Rule: __builtin_to_rx_cz
      Total Cost: 4
      Basis Counts:
        - CZ{}{wires:2}{}: 2
        - RX{0:[f64]}{wires:1}{}: 2
    ...
  ```

* When the graph-based decomposition solver cannot reach the target gate set, the error now lists
  the actual operators that could not be decomposed (e.g. arbitrary-angle rotations) and the rules
  it tried, instead of only naming the top-level operator.
  [(#3246)](https://github.com/PennyLaneAI/catalyst/pull/3246)

* PennyLane2's :class:`~pennylane2.TrotterCDF` and :class:`~pennylane2.TrotterCGF` operators, which
  carry numeric molecular or vibrational Hamiltonians, can now be decomposed with graph-based
  decomposition, including their adjoint and controlled versions.
  [(#3147)](https://github.com/PennyLaneAI/catalyst/pull/3147)
  [(#3235)](https://github.com/PennyLaneAI/catalyst/pull/3235)

  The numeric Hamiltonian's array leaves are passed to a decomposition rule as operands rather than
  being baked into the rule body as constants, so a rule sees the concrete tensors at runtime. This
  now holds for the hand-written symbolic (`C(Op)` / `Adjoint(Op)`) rules as well as the base rules.

  Real matrix parameters of arbitrary rank are also cached during `--adjoint-lowering`: a real `f64`
  tensor of any rank (e.g. a `BasisRotation`'s `tensor<NxNxf64>`) is now recorded
  element-by-element, where before only scalar/rank-1 real tensors and complex matrices were
  handled. This lets `qp.adjoint(TrotterCDF)`/`qp.adjoint(TrotterCGF)` reach
  `Adjoint(BasisRotation)` and back.

  Composed control-and-adjoint operators (`C(Adjoint(op))`, reached by either
  `qp.ctrl(qp.adjoint(op))` or `qp.adjoint(qp.ctrl(op))`) can now be decomposed. A new synthesis
  pathway controls each registered `Adjoint(op)` rule, reducing the adjoint under control
  (`C(Adjoint(RZ)) -> C(RZ)`) so that the registered `C(op)` rules can terminate it
  (`C(RZ) -> CRZ`); plain distribution alone cannot reach this, as it bottoms out at doubly-modified
  primitives such as `C(Adjoint(GlobalPhase))` that only registered rules terminate. Mixed
  :func:`~pennylane2.ctrl`/:func:`~pennylane2.adjoint` of `TrotterCDF`/`TrotterCGF` now decompose as
  a result.

* Controlled :class:`~pennylane2.GlobalPhase` operations now decompose to ordinary gates that
  devices support: :class:`~pennylane2.PhaseShift` on the control wire when possible, or
  :class:`~pennylane2.ControlledPhaseShift` for multiple controls. The common single-control case
  no longer lowers as a controlled ``gphase``. This comes from an updated PennyLane2 dependency.
  [(#3323)](https://github.com/PennyLaneAI/catalyst/pull/3323)

* PennyLane2's new :func:`~pennylane2.analyze` function can report resource counts after the
  device's own preprocessing passes have run. To support this, a `post-device-pipeline` has been
  added to the transform sequence of each QNode.
  [(#3312)](https://github.com/PennyLaneAI/catalyst/pull/3312)

* A new :func:`~pennylane2.capture.symbolic_array` function creates an array known only by its shape
  and dtype inside a QNode. This is useful for dry runs and resource estimation when concrete values
  are not available. It is lowered to a new `catalyst::symbolic_array` operation.
  [(#2982)](https://github.com/PennyLaneAI/catalyst/pull/2982)

* The `ResourceAnalysis` pass can now report concrete resource counts for nested loops in cases
  where the bounds of an inner loop are directly dependent on the loop variable of a static outer
  loop.
  [(#3140)](https://github.com/PennyLaneAI/catalyst/pull/3140)

  For example, this program reports a total of `56` `PauliX` operations, since the number of
  iterations of the inner loops can be statically determined from the outer loop:

  ```python
  import pennylane2 as qp

  @qp.qjit(autograph=True)
  @qp.qnode(qp.device("null.qubit", wires=1))
  def circuit():
      for i in range(8):
          for j in range(i):
              for _ in range(j):
                  qp.PauliX(0)

      return qp.expval(qp.X(0))
  ```

  ```pycon
  >>> resources = qp.analyze(circuit, level=0)().resources
  >>> print(resources.quantum_operations["PauliX"])
  56
  ```

* Resource counts for circuits with dynamic conditionals, such as branches on mid-circuit
  measurement results, can now be expected values instead of worst-case values. The
  `ResourceAnalysis` pass has a new compiler hint for conditional operations (`scf.if` and
  `scf.index_switch`). The operations in question can be annotated with either a
  `catalyst.estimated_probability` or `catalyst.estimated_probabilities` attribute, respectively,
  to indicate the expected probability distribution over the branches. The counted resources are
  then scaled proportionally and summed.
  [(#3059)](https://github.com/PennyLaneAI/catalyst/pull/3059)
  [(#3195)](https://github.com/PennyLaneAI/catalyst/pull/3195)

  In Python, decorate a :func:`~pennylane2.cond` branch with `qp.hint({"branch-prob": p})`, where
  `p` is the probability that the branch is taken:

  ```python
  @qp.qjit
  @qp.qnode(qp.device("null.qubit", wires=2))
  def circuit():
      qp.RY(0.4, 0)
      m = qp.measure(0)

      @qp.cond(m)
      @qp.hint({"branch-prob": 0.25})
      def correction():
          for _ in range(4):
              qp.X(1)

      correction()
      return qp.expval(qp.Z(1))
  ```

  The four `PauliX` gates in the branch are counted as one expected gate:

  ```pycon
  >>> qp.analyze(circuit)().resources.quantum_operations
  {'MidCircuitMeasure': 1, 'PauliX': 1, 'RY': 1}
  ```

  Without the hint, the branch is counted in full (`'PauliX': 4`), and :func:`~pennylane2.analyze`
  warns that it is reporting the maximum resources across all branches.

* The `ResourceAnalysis` pass now reports each loop body and each subroutine as its own entry
  instead of folding their gate counts into the caller. Loops with constant bounds appear as
  `for_loop_<N>` with their trip count. Loops with dynamic bounds appear as `dyn_for_loop_<N>` with
  a stable identifier, and totals across the call graph are computed on demand. This shows where a
  circuit's resources come from.
  [(#2782)](https://github.com/PennyLaneAI/catalyst/pull/2782)
  [(#2900)](https://github.com/PennyLaneAI/catalyst/pull/2900)

* The `ResourceAnalysis` pass now supports IR in reference semantics natively, so resource analysis
  no longer needs an extra conversion step before it runs.
  [(#2923)](https://github.com/PennyLaneAI/catalyst/pull/2923)

* Resource analysis now reports circuit depth for Pauli-based computation (PBC) programs. The
  `ResourceAnalysis` pass JSON output includes `depth` for worst-case PBC layer depth
  (`any_commuting_depth` / `qubit_disjoint_depth`) per function and lifted loop entry, including
  commuting vs disjoint-qubit layer grouping and worst-case depth across ``scf.if`` /
  ``scf.index_switch`` branches and statically-bounded ``scf.for`` loops.
  [(#2863)](https://github.com/PennyLaneAI/catalyst/pull/2863)
  [(#2876)](https://github.com/PennyLaneAI/catalyst/pull/2876)
  [(#2877)](https://github.com/PennyLaneAI/catalyst/pull/2877)
  [(#2879)](https://github.com/PennyLaneAI/catalyst/pull/2879)
  [(#2884)](https://github.com/PennyLaneAI/catalyst/pull/2884)
  [(#2967)](https://github.com/PennyLaneAI/catalyst/pull/2967)

* The `ResourceAnalysis` pass now supports pluggable resource metrics through the
  `ResourceResultExtension`/`ResourceAnalysisExtension` interface and a self-registering global
  registry. Dialects and plugins can contribute additional per-function resource data
  (such as PBC circuit depth) without modifying the core analysis.

  A metric is added by defining a value object, an analysis that fills it, and
  registering that analysis with the global registry:

  ```cpp
  // 1. Per-function value object; shows up in the JSON under name().
  class TCountExtension : public ResourceResultExtension {
   public:
    llvm::StringRef name() const override { return "t_count"; }
    llvm::json::Value toJson() const override { return tCount; }
    // Accumulated in collect(), so define how it combines and scales.
    void mergeWith(const ResourceResultExtension &other, MergeMethod method) override {
      tCount += static_cast<const TCountExtension &>(other).tCount;  // use `method` for max/min
    }
    void multiplyBy(double factor) override { tCount *= factor; }
    double tCount = 0;
  };

  // 2. Analysis that fills it, one operation at a time.
  class TCountAnalysis : public ResourceAnalysisExtensionOf<TCountExtension> {
   public:
    llvm::StringRef name() const override { return "t_count"; }
   protected:
    void collect(mlir::Operation *op, TCountExtension &ext, bool isAdjoint) override {
      if (isTGate(op)) ext.tCount += 1;
    }
  };

  // 3. Self-register from your dialect or plugin (no core changes needed).
  REGISTER_RESOURCE_ANALYSIS_EXTENSION(std::make_unique<TCountAnalysis>());
  ```

  The metric then appears under its `name()` key (`"t_count"`) in each function's JSON
  output. Override `analyze(Region&, Ext&, bool)` instead of, or alongside, `collect` to
  compute a metric per region rather than per operation (as `PBCDepthExtension` does).
  [(#3070)](https://github.com/PennyLaneAI/catalyst/pull/3070)

* The `ResourceAnalysis` pass now counts quantum, measurement, and allocation
  ops through dialect-agnostic MLIR OpInterfaces instead of hard-coded check.
  New dialects can opt in by implementing these interfaces without changing
  the analysis.
  [(#3025)](https://github.com/PennyLaneAI/catalyst/pull/3025)

* The `ResourceAnalysis` pass JSON output has been standardized into a nested schema.
  Gate counts are grouped by wire count under `quantum_operations`, function metadata
  lives under `metadata`, qubit counts under `num_qubits`, static and dynamic calls
  under `function_calls.static` / `function_calls.dynamic`, measurement processes under
  `measurement_processes`, and pluggable metrics under `extended_fields`. Code that reads this
  JSON output directly must be updated to the new layout.
  [(#3076)](https://github.com/PennyLaneAI/catalyst/pull/3076)

* :func:`~pennylane2.analyze` now reports realistic resource estimates for the `gridsynth` pass,
  based on the average gate sequences it produces at runtime. Expected (fractional) counts in the
  `ResourceAnalysis` output are no longer rounded before being multiplied by loop trip counts.
  [(#3308)](https://github.com/PennyLaneAI/catalyst/pull/3308)

* :func:`~pennylane2.transforms.gridsynth` now produces correct, deterministic decompositions for
  any `epsilon` down to `1e-15`, and invalid angles or `epsilon` values raise an error.
  [(#3333)](https://github.com/PennyLaneAI/catalyst/pull/3333)

* With `ppr_basis=True`, :func:`~pennylane2.transforms.gridsynth` now moves all Clifford gates of a
  sequence past its `T` gates. Each sequence consists of one :math:`\pi/8` Pauli product rotation
  per T gate, about :math:`\pm X`, :math:`\pm Y` or :math:`\pm Z`, with signs chosen such that no
  Clifford gates remain. Only short sequences with few `T` gates may end with up to two Clifford
  Pauli product rotations. Previously, there was about one Clifford rotation for every two
  :math:`\pi/8` rotations. The number of :math:`\pi/8` rotations is unchanged.
  [(#3398)](https://github.com/PennyLaneAI/catalyst/pull/3398)

* Circuits containing ``CZ`` and ``CY`` gates can now be converted to Pauli product rotations with
  :func:`~pennylane2.transforms.to_ppr`, without decomposing those gates first.
  [(#3009)](https://github.com/PennyLaneAI/catalyst/pull/3009)
  [(#3327)](https://github.com/PennyLaneAI/catalyst/pull/3327)

* PennyLane2's discrete Pauli product rotations (`PPR_2`, `PPR_4` and `PPR_8`) are now converted
  directly to `pbc.ppr` by :func:`~pennylane2.transforms.to_ppr` instead of being decomposed first,
  which makes compilation cheaper.
  [(#3185)](https://github.com/PennyLaneAI/catalyst/pull/3185)
  [(#3262)](https://github.com/PennyLaneAI/catalyst/pull/3262)
  [(#3319)](https://github.com/PennyLaneAI/catalyst/pull/3319)

* Grouping Pauli-based computation operations into layers is now faster for large circuits.
  Commutation checks now use packed binary symplectic bases for large overlapping layers, instead of
  comparing each operation against every operation already in the layer.
  [(#3095)](https://github.com/PennyLaneAI/catalyst/pull/3095)

* Pauli product measurements can now be used with the legacy frontend (``qjit(capture=False)``),
  through a new `catalyst.pauli_measure` function. Use it in place of
  :func:`~pennylane2.pauli_measure`, which the legacy frontend does not support.
  [(#2816)](https://github.com/PennyLaneAI/catalyst/pull/2816)

* The ``--partition-layers`` pass now supports a ``disjoint-qubit`` option to group PBC ops
  into the same layer only when they act on disjoint qubits. By default, commuting ops on
  overlapping qubits may still be merged into one layer.
  [(#2858)](https://github.com/PennyLaneAI/catalyst/pull/2858)

* PBC operations now have reference-semantics versions, along with conversions to and from value
  semantics, so passes that work in reference semantics can be applied to Pauli-based computation
  programs.
  [(#3136)](https://github.com/PennyLaneAI/catalyst/pull/3136)
  [(#3305)](https://github.com/PennyLaneAI/catalyst/pull/3305)

* A `pbc-ref-collapse-if-ppr` pass has been added, which turns `scf.if` branches that only apply
  pi/2 `pbc.ref.ppr` operations into conditional `pbc.ref.ppr` operations, so that they no longer
  need host control flow.
  [(#3435)](https://github.com/PennyLaneAI/catalyst/pull/3435)

* A `remove-global-phases` pass has been added, which deletes `quantum.gphase` operations without
  control wires. A global phase without controls has no observable effect, so removing it makes
  circuits smaller. Apply it with `qp.transform(pass_name="remove-global-phases")`.
  [(#3143)](https://github.com/PennyLaneAI/catalyst/pull/3143)

  ```python
  remove_global_phases = qp.transform(pass_name="remove-global-phases")

  @qp.qjit
  @qp.qnode(qp.device("lightning.qubit", wires=1))
  def circuit(x: float):
      qp.GlobalPhase(0.3)
      qp.RX(x, 0)
      qp.GlobalPhase(x)
      return qp.expval(qp.Z(0))
  ```

  ```pycon
  >>> qp.analyze(circuit)(0.5).resources.quantum_operations
  {'GlobalPhase': 2, 'RX': 1}
  >>> qp.analyze(remove_global_phases(circuit))(0.5).resources.quantum_operations
  {'RX': 1}
  ```

* The compiler no longer treats gates on different qubits of the same register as depending on
  each other. This exposes more independent qubits to later optimizations and analyses, and
  simplifies the IR. To do this, `quantum.extract` canonicalization now looks through a
  `quantum.insert` at a distinct static index, rewriting the extract to read from the register
  feeding the insert and sinking the bypassed insert below the gates acting on the extracted qubits.
  This removes the false data dependency between wires that act on different qubits of the same
  register and leaves extracts grouped above the gates and inserts below them.
  [(#2965)](https://github.com/PennyLaneAI/catalyst/pull/2965)
  [(#3240)](https://github.com/PennyLaneAI/catalyst/pull/3240)

* Programs containing `scf.execute_region` operations with quantum values now raise a clear error
  in the `--convert-to-value-semantics` and `--convert-to-reference-semantics` passes, instead of
  crashing the compiler.
  [(#3238)](https://github.com/PennyLaneAI/catalyst/pull/3238)

* The `--convert-to-value-semantics` and `--convert-to-reference-semantics` passes now collect
  subroutine symbol uses only once instead of once per subroutine. This speeds up compilation of
  programs with many subroutines.
  [(#3341)](https://github.com/PennyLaneAI/catalyst/pull/3341)

* PennyLane2 `Backline` devices can now be compiled with `qjit`. The device's placement of its
  controller and coprocessors is serialized to the `catalyst.backline` module attribute and
  compiled through the transport passes.
  [(#3068)](https://github.com/PennyLaneAI/catalyst/pull/3068)

* A PennyLane2 `Backline` can now have a controller alone, with `transport="none"` and no
  coprocessors. With this option, no transport session is opened, and the controller can still
  be dispatched to an executor of its own.
  [(#3255)](https://github.com/PennyLaneAI/catalyst/pull/3255)

* A runtime transport interface has been added. Backend devices implement it so that a Backline
  controller and its coprocessors can communicate, on local or remote executors.
  [(#3043)](https://github.com/PennyLaneAI/catalyst/pull/3043)
  [(#3045)](https://github.com/PennyLaneAI/catalyst/pull/3045)

* A CPU transport backend built on libibverbs has been added, which implements the controller and
  coprocessor session roles over RDMA. This lets a Backline controller and its coprocessors on
  different machines exchange messages.
  [(#3062)](https://github.com/PennyLaneAI/catalyst/pull/3062)

* A GPU transport backend has been added, which implements the coprocessor session role.
  [(#3069)](https://github.com/PennyLaneAI/catalyst/pull/3069)

* CPU and GPU Backline transport backends using `memcpy` have been added. They exchange messages
  through direct memory copies instead of RDMA, so Backline programs can be prototyped on a single
  machine without RDMA hardware.
  [(#3113)](https://github.com/PennyLaneAI/catalyst/pull/3113)

* Backline messages larger than 8 bytes now travel over every transport in a variable-length frame
  (BLV): a 32 B header, the payload and a completion word written last. The compiler picks the
  16 B frame when requests and replies fit in 8 B, so such programs compile as before, and the
  variable-length one otherwise, writing it into both ends' backend configs. The `cpu_verbs`
  and `memcpy` backends carry any size. Each ring has 256 slots unless a node's backend config sets
  `frame_slots=<n>`, a power of two, which the compiler passes to every node; FPGA controllers
  always use 256 slots. Over RDMA, ends with different frame configs fail to connect.
  [(#3379)](https://github.com/PennyLaneAI/catalyst/pull/3379)

* Backline's persistent GPU kernels now read requests and write replies through the shared frame
  codec, so a GPU coprocessor's replies carry the request's fn_id like every other transport's, and
  Catalyst's own GPU kernels (`gpu_echo_launcher`, `gpu_steane_launcher`) carry messages of any
  size over `memcpy` and `gpu_verbs`. Other persistent kernels, such as PennyLane2's Triton
  decoders, still carry at most 8 B.
  [(#3383)](https://github.com/PennyLaneAI/catalyst/pull/3383)

* The memcpy transport now carries messages of any size in each direction, as set by a PennyLane2
  :class:`~pennylane2.Controller`'s `in_bytes` and `out_bytes`.
  [(#3281)](https://github.com/PennyLaneAI/catalyst/pull/3281)

  ```python
  ctrl = qp.Controller(in_bytes=120, out_bytes=121)
  dev = qp.Backline(controller=ctrl, coprocessors=[coproc], transport="memcpy")
  ```

* Reply buffers on FPGA controllers are now allocated in dedicated BRAM, using a new
  `XMEM_REPLY_BRAM` memory type.
  [(#3148)](https://github.com/PennyLaneAI/catalyst/pull/3148)

* The compiler can now generate the communication between a Backline controller and its
  coprocessors, including sending error-correction syndromes to a coprocessor's decoder:

  - A new `Transport` MLIR dialect provides typed ops for driving a transport session's lifecycle
    at the IR level.
    [(#3047)](https://github.com/PennyLaneAI/catalyst/pull/3047)

  - A `convert-transport-to-llvm` pass lowers the `Transport` dialect ops to the transport
    runtime CAPI.
    [(#3048)](https://github.com/PennyLaneAI/catalyst/pull/3048)

  - An `inject-transport-session` pass reads the `catalyst.backline` module attribute and emits
    the transport session lifecycle into the host entry function.
    [(#3063)](https://github.com/PennyLaneAI/catalyst/pull/3063)

  - A `BufferizableOpInterface` implementation has been added for the `Transport` dialect ops.
    [(#3064)](https://github.com/PennyLaneAI/catalyst/pull/3064)

  - A `lower-decode-to-transport` pass replaces each `qecp.decode_esm_css` with a transport
    kick/collect round over its buffers.
    [(#3066)](https://github.com/PennyLaneAI/catalyst/pull/3066)

* An X/Z syndrome decode can now be routed to its own decoder in a backline coprocessor.
  `qecp.decode_esm_css` carries an optional `check_type` attribute recording which check family a
  syndrome came from, which `lower-decode-to-transport` maps to a `decoder_id` on `transport.kick`.
  [(#3092)](https://github.com/PennyLaneAI/catalyst/pull/3092)

* The `catalyst.custom_call` operation now accepts an optional `backend_config` attribute,
  which allows backend-specific configuration to be attached to custom calls. Later passes use it
  to decide where a call is dispatched.
  [(#3037)](https://github.com/PennyLaneAI/catalyst/pull/3037)

* :func:`~pennylane2.runtime_call` can now be lowered to an ordinary `catalyst.custom_call`. The
  shared library exporting the symbol is given via `qp.runtime_declare(..., library=...)` (or
  `runtime_call(..., library=...)`) and recorded on the module so the compiler links it. A local
  call may take a `buf` argument and may return nothing (a `void` call is kept for its side
  effects), neither of which a dispatched call allows.
  [(#3101)](https://github.com/PennyLaneAI/catalyst/pull/3101)

* QNodes can now run in a separate executor process, such as on a remote machine.
  `catalyst.Executor` deploys and manages that process. The compiler and runtime pieces behind
  this are:

  - `executor` dialect models the session lifecycle through an `!executor.session` handle that is
    threaded from `executor.open` through `send_binary`, `launch`, `call`, and `close`.
    [(#2909)](https://github.com/PennyLaneAI/catalyst/pull/2909)

  - `--convert-executor-to-llvm` pass that lowers each `executor` op to a call into the
    `__catalyst__executor__*` C-ABI runtime, marshalling string endpoints, memref descriptors, and
    per-argument metadata.
    [(#2910)](https://github.com/PennyLaneAI/catalyst/pull/2910)

  - Host-side runtime (`rt_executor`) that backs those symbols. It opens a TCP connection to the
    executor and uses LLVM's ORC v2 EPC as the wire protocol to ship cross-compiled kernel objects
    into the remote JIT.
    [(#2915)](https://github.com/PennyLaneAI/catalyst/pull/2915)

  - Added `executor.launch_async` and `executor.await` ops, paired by a new `!executor.token` type
    to the executor dialect along with the necessary lowerings. This allows one to start an async
    kernel on a background host thread and join it later.
    [(#3073)](https://github.com/PennyLaneAI/catalyst/pull/3073)
    [(#3031)](https://github.com/PennyLaneAI/catalyst/pull/3031)
    [(#3030)](https://github.com/PennyLaneAI/catalyst/pull/3030)

  - The `catalyst-executor` server, which receives objects, maps them and calls them, has been
    added to Catalyst.
    [(#3088)](https://github.com/PennyLaneAI/catalyst/pull/3088)

  - A `catalyst.Executor` has been added for deploying and managing the `catalyst-executor` process
    that cross-compiled objects are dispatched to.
    [(#3082)](https://github.com/PennyLaneAI/catalyst/pull/3082)
    [(#3119)](https://github.com/PennyLaneAI/catalyst/pull/3119)

* Catalyst can now cross-compile target nested modules to standalone object files and
  either statically link them into the host program or ship them to an executor for dispatch.
  This is what lets part of a program run on a remote executor.
  [(#3033)](https://github.com/PennyLaneAI/catalyst/pull/3033)

* The `catalyst.launch_kernel` operation is now bufferizable, which is needed to launch a QNode on
  a remote executor.
  [(#3024)](https://github.com/PennyLaneAI/catalyst/pull/3024)

* A remote `Executor` now takes its sudo password from an environment variable named by
  `sudo_password_env=`, so the password is no longer directly in source, config files or reprs.
  Once read, the password is held in a `Secret` that prints as `***`, so it does not leak
  through logs or tracebacks.
  [(#3309)](https://github.com/PennyLaneAI/catalyst/pull/3309)

* A `debug.instrumentation` session now shows time taken during link stage
  [(#3580)](https://github.com/PennyLaneAI/catalyst/pull/3580)

* IR amplification for circuits whose gate parameters are computed from runtime values
  (e.g. `qp.TrotterProduct` with runtime Hamiltonian coefficients) is drastically reduced.
  The new `scalarize-tensor-extracts` pass computes gate angles using scalar arithmetic,
  and the default pipeline fuses remaining elementwise operations. This reduces the
  number of temporary tensors that require allocations during bufferization.
  [(#3013)](https://github.com/PennyLaneAI/catalyst/pull/3013)

<h3>Breaking changes 💔</h3>

* Catalyst's legacy AutoGraph implementation has been removed.
  `qjit(autograph=True, capture=False)` now raises `ValueError`.
  `catalyst.run_autograph`, `catalyst.autograph_source`, `catalyst.disable_autograph`, 
  `catalyst.autograph_ignore_fallbacks`, `catalyst.autograph_strict_converstion`, and
  `catalyst.AutoGraphError` are all removed. Use `capture=True` instead.
  [(#3617)](https://github.com/PennyLaneAI/catalyst/pull/3617)

* Development builds now require PennyLane2. Use `import pennylane2 as qp`;
  the `catalyst` import and package version scheme remain unchanged.
  These builds no longer support PennyLane Classic (``pennylane<=0.45.1``).
  [(#3505)](https://github.com/PennyLaneAI/catalyst/pull/3505)

* Catalyst no longer installs PennyLane2 or Lightning automatically. Use a compatible PennyLane2
  release that includes Catalyst and an execution backend. For development, `make frontend`
  installs the versions pinned in `.dep-versions` alongside the Catalyst checkout. The current
  Python frontend still requires PennyLane2.
  [(#3514)](https://github.com/PennyLaneAI/catalyst/pull/3514)

* Captured operators now use PennyLane2's `Operator` class, formerly named `Operator2`, while
  the legacy operation class is named `LegacyOperator`.
  [(#3524)](https://github.com/PennyLaneAI/catalyst/pull/3524)

* Decomposition no longer falls back to the legacy `compute_decomposition` methods when the
  graph-based system cannot decompose an operator. It raises an error instead.
  [(#3058)](https://github.com/PennyLaneAI/catalyst/pull/3058)

* Removed the `@decomposition_rule` decorator from Catalyst. Decomposition rules should be
  registered using `@register_resources` using PennyLane2.
  [(#3568)](https://github.com/PennyLaneAI/catalyst/pull/3568)

* The `register-decomp-rule-resource` pass has been removed, since rules are now attributed
  on-demand via `ResourceAnalysis`.
  [(#3432)](https://github.com/PennyLaneAI/catalyst/pull/3432)

* Removes support for `Transform.plxpr_transform` from :func:`~pennylane2.qjit`.
  All transforms must now have an MLIR or xDSL implementation and a corresponding `pass_name`.
  [(#2853)](https://github.com/PennyLaneAI/catalyst/pull/2853)

* Removed ``catalyst.pipeline``, ``catalyst.passes.apply_pass``,
  ``catalyst.passes.apply_pass_plugin``, ``catalyst.passes.Pass``,
  ``catalyst.passes.PassPlugin``, and the ``circuit_transform_pipeline`` argument of
  :func:`~.qjit`. Apply transforms with :func:`~pennylane2.transform` and
  :class:`~pennylane2.CompilePipeline` on individual QNodes instead.
  [(#3324)](https://github.com/PennyLaneAI/catalyst/pull/3324)

* The `lazy` argument has been removed from `catalyst.adjoint`, matching
  :func:`~pennylane2.adjoint`. Adjoint construction is always symbolic, and captured adjoint
  regions no longer carry `lazy` metadata. Construct known inverse gates directly
  when an explicit inverse representation is required.
  [(#3394)](https://github.com/PennyLaneAI/catalyst/pull/3394)

* `catalyst.logging` has been removed. `pennylane2.logging` should be used instead.
  [(#3283)](https://github.com/PennyLaneAI/catalyst/pull/3283)

* Python 3.11 is no longer supported. Catalyst now requires Python 3.12 or newer.
  [(#2974)](https://github.com/PennyLaneAI/catalyst/pull/2974)

* Support for `qjit` integration with `cudaq` has been removed in order to feasibly drop support
  for Python 3.11.
  [(#2984)](https://github.com/PennyLaneAI/catalyst/pull/2984)

* Catalyst's xDSL dependencies have been updated to `xdsl` 0.63.0 and `xdsl-jax` 0.5.2.
  [(#2840)](https://github.com/PennyLaneAI/catalyst/pull/2840)

* Removes :func:`~.passes.ppm_specs` and the ``--ppm-specs`` MLIR pass. Use
  :func:`~pennylane2.analyze` and the ``ResourceAnalysis`` pass instead for PPR/PPM resource counts
  and PBC layer depth (``any_commuting_depth`` / ``qubit_disjoint_depth``).
  [(#3081)](https://github.com/PennyLaneAI/catalyst/pull/3081)

* The ``ResourceAnalysis`` pass no longer reports PBC Pauli product rotations and measurements
  with an ``Adjoint(...)`` prefix. Resource keys such as ``Adjoint(PPR-pi/4)`` and ``Adjoint(PPM)``
  are now counted under ``PPR-pi/4`` and ``PPM`` instead.
  [(#3210)](https://github.com/PennyLaneAI/catalyst/pull/3210)

* Instrumentation no longer reports `programsize` for the high-level `compile` stage,
  since the compiler no longer returns an IR string to Python in addition to producing
  compiled object code.
  [(#3403)](https://github.com/PennyLaneAI/catalyst/pull/3403)

* The Catalyst CLI now exposes LLVM transformations separately from object code generation, via
  the `--tool=llvm-opt` option. Originally this was part of the same tool that is responsible
  for object code generation (`--tool=llc`).
  Combined "tools" are now also exposed via `--tool=opt-translate` and `--tool=opt-translate-llvm`
  for compilation from MLIR to a stage before object code generation.
  [(#3402)](https://github.com/PennyLaneAI/catalyst/pull/3402)

* Catalyst now provides its own :func:`~.polynomial_extrapolate` and
  :func:`~.exponential_extrapolate` functions for use with :func:`~.mitigate_with_zne`, replacing
  ``pennylane.noise.poly_extrapolate`` and ``pennylane.noise.exponential_extrapolate``, which have
  been removed from PennyLane2.
  [(#3289)](https://github.com/PennyLaneAI/catalyst/pull/3289)

* A Backline per-message coprocessor function (`CoprocessorFn`, `CatalystCoprocessorFn` in
  `TransportABI.h`) is now called with the message's payload, its length and its fn_id,
  `fn(payload, len, fn_id, out, out_cap, ctx)`, on every transport, instead of with the raw
  frame. A function written for the previous signature reads its payload at the same pointer but
  must take the extra `fn_id` argument, and no longer subtracts a frame trailer from the length.
  [(#3379)](https://github.com/PennyLaneAI/catalyst/pull/3379)

* A Backline launcher, the function a GPU coprocessor calls once to start its persistent kernel,
  must now export `<symbol>_info` reporting `abi_version` 2 or later, and its kernel must answer
  each request with a frame laid out as `CoprocLaunchDesc` describes, in the slot stride and
  frame mode it now carries. The runtime refuses a launcher without it, rather than letting the
  session wait for replies the old layout never produces. PennyLane2's Triton decoders need the
  matching PennyLane2 release.
  [(#3383)](https://github.com/PennyLaneAI/catalyst/pull/3383)

* A `memcpy` transport session whose backend config has no `frame` keys now uses the 16 B frame, and
  refuses messages over 8 bytes. Programs compiled with Catalyst are unaffected, since the compiler
  writes the keys; code that creates such sessions directly adds `frame=blv;frame_payload=<bytes>`.
  [(#3379)](https://github.com/PennyLaneAI/catalyst/pull/3379)

* The FPGA transport backends no longer read the `ring` and `stride_log2` config keys. Their ring
  comes from the frame keys every backend reads, so a config sets its slot count with
  `frame_slots`.
  [(#3379)](https://github.com/PennyLaneAI/catalyst/pull/3379)

* The Backline transport backend ABI is now version 3. A coprocessor backend built against an
  earlier version is refused when its session is created, since it would call coprocessor
  functions with the previous signature; rebuild it against this Catalyst. Controller backends of
  earlier versions keep working.
  [(#3379)](https://github.com/PennyLaneAI/catalyst/pull/3379)

* A Backline transport backend registered with `register_backend`, an entry point or a manifest,
  whose `max_payload_bytes` or `max_reply_bytes` is above 8 or unlimited, must now list `"blv"` in
  its `frame_modes`, since such messages travel in BLV frames. Registering one without it raises a
  `ValueError`.
  [(#3379)](https://github.com/PennyLaneAI/catalyst/pull/3379)

<h3>Bug fixes 🐛</h3>

* Decomposition rules registered for a specific operator power, such as `"Pow(PauliX)"` or
  `"Pow(CRX)"`, are now found when compiling, because rules are looked up for the operator
  instance instead of its class. Fractional and negative powers such as `qp.pow(qp.X(0), 0.5)`
  and `qp.pow(qp.CRX(x, wires=[0, 1]), 0.5)` now compile.
  [(#3582)](https://github.com/PennyLaneAI/catalyst/pull/3582)

* Fixed a bug where costs from PennyLane2's `GateSet` objects were ignored by the
  `graph-decomposition` pass.
  [(#3565)](https://github.com/PennyLaneAI/catalyst/pull/3565)

* The Python decomposition fallback now converts `None`-valued static attributes
  back from MLIR instead of aborting with an unsupported-attribute error.
  [(#3385)](https://github.com/PennyLaneAI/catalyst/pull/3385)

* Fixed a bug where graph decomposition ignored entries in `fixed_decomps` that
  use a string key containing parentheses, such as `"C(PauliZ)"` or `"Adjoint(TemporaryAND)"`.
  [(#3336)](https://github.com/PennyLaneAI/catalyst/pull/3336)

* Graph-based decomposition now handles operators with a nested-operator ("hybrid") argument, such
  as `GQSP`. Previously the operator counted the nested operator's wires among its own, but the
  generated decomposition rule did not, so `decompose-lowering` built a `tensor.from_elements`
  of the wrong arity and aborted the compiler (`SIGABRT`). The rule's wire is now kept
  consistent with the operator, and `decompose-lowering` emits a clear error (instead
  of crashing) if any such rule/operator inconsistency is found during the circuit rewrite.
  [(#3322)](https://github.com/PennyLaneAI/catalyst/pull/3322)

* Fixed decomposition rules that call jitted classical helpers (e.g. from a `QROM` decomposition)
  from inside a `quantum.ctrl` or `quantum.adjoint` region. Those helpers are now inlined into the
  rule body so each rule is self-contained, instead of leaving a dangling call.
  [(#3242)](https://github.com/PennyLaneAI/catalyst/pull/3242)

* Subroutines converted by `convert-to-reference-semantics` now take registers of dynamic size,
  `!qref.reg<?>`, and call sites cast registers of static size with the new `qref.cast` operation.
  Decompose lowering casts the registers it passes to rules in the same way. Before, a
  subroutine's register type was copied from its first call site, so a subroutine called with
  registers of different sizes failed with a `func.call` operand type mismatch.
  [(#3506)](https://github.com/PennyLaneAI/catalyst/pull/3506)

* Adjoint lowering now correctly handles gate control values computed inside loops or
  conditional branches.
  [(#3342)](https://github.com/PennyLaneAI/catalyst/pull/3342)

* `adjoint-lowering` no longer fails on gates whose parameter is a wide-integer tensor. Integer and
  boolean gate parameters (e.g. a `QROM` `tensor<Nxi64>` bitstring) are now recorded in a dedicated
  i64 cache buffer during adjoint reversal, zero-extended in and truncated out, instead of being
  round-tripped through the f64 buffer.
  [(#3265)](https://github.com/PennyLaneAI/catalyst/pull/3265)

* Fixed support of region-based adjoint (`qp.adjoint(qfunc)()`) when used in conjunction with
  dynamic qubit allocation.
  [(#2933)](https://github.com/PennyLaneAI/catalyst/pull/2933)

  For instance, the following would previously fail:

  ```python
  def fun(w):
      with qp.allocate(1) as qs:
          qp.S(qs[0])
      qp.X(w)

  @qp.qjit
  @qp.qnode(qp.device("null.qubit", wires=1))
  def circuit():
      qp.adjoint(fun)(0)
      return qp.probs()
  ```

  with the error message:

  ```
  CompileError: catalyst failed with error code 1: Failed to run pipeline: QuantumCompilationStage
  Compilation failed:
  circuit:31:9: error: Unhandled operation in adjoint region
  circuit:31:9: note: see current operation: "quantum.dealloc"(%13) : (!quantum.reg) -> ()
  ```

* Adjoint lowering now supports gates with integer or boolean parameters (e.g. a `MultiX`
  `tensor<Nxi1>` bitstring) defined inside control flow. Such parameters are cached and rebuilt
  through the parameter buffer via an exact round-trip, alongside the existing float and complex
  support.
  [(#3242)](https://github.com/PennyLaneAI/catalyst/pull/3242)

* `adjoint-lowering` no longer aborts when an extract inside an adjoint region reads the
  register from before an insert at another index. When the register an extract reads is replaced
  by something other than a single insert, the pass now reports an error instead of aborting.
  [(#3409)](https://github.com/PennyLaneAI/catalyst/pull/3409)

* `gridsynth` now correctly discretizes adjoint rotations and rotations inside
  :func:`~pennylane2.adjoint` regions. Control lowering now raises an error for function calls
  inside :func:`~pennylane2.ctrl` regions instead of silently dropping the control.
  [(#3330)](https://github.com/PennyLaneAI/catalyst/pull/3330)

* Fixed mixed static and dynamic `control_values` for callable :func:`~pennylane2.ctrl`.
  [(#3373)](https://github.com/PennyLaneAI/catalyst/pull/3373)

* Controlled quantum regions now keep track of the `work_wire_type` passed from
  :func:`~pennylane2.ctrl`.
  [(#3366)](https://github.com/PennyLaneAI/catalyst/pull/3366)
  [(#3376)](https://github.com/PennyLaneAI/catalyst/pull/3376)
  [(#3412)](https://github.com/PennyLaneAI/catalyst/pull/3412)
  [(#3453)](https://github.com/PennyLaneAI/catalyst/pull/3453)

* Fixed two bugs where the `to-ppr` pass applied the wrong global phase. Adjoint Clifford+T gates
  (`H`, `S`, `T`, `X`, `Y`, `Z`, `CNOT`, `CY` and `CZ`) received the phase of the non-adjoint gate
  instead of its negation. Rotation gates (`RX`, `RY`, `RZ`, `IsingXX`, `IsingYY`, `IsingZZ`,
  `MultiRZ` and `PauliRot`) lost a global phase of -1 when their angle was reduced by an odd
  multiple of 2π. For example, `RX(2π)`, which equals `-I`, was removed without a global phase.
  [(#3556)](https://github.com/PennyLaneAI/catalyst/pull/3556)

* Canonicalizing an identity-only Pauli product rotation (`pbc.ppr`, `pbc.ppr.arbitrary`, or
  `pbc.ref.ppr`) now replaces it with the corresponding global phase instead of erasing it.
  Correspondingly, the `to-ppr` pass now removes `Identity` gates instead of converting them
  into identity-only Pauli product rotations, which had an incorrect global phase of -1.
  [(#3571)](https://github.com/PennyLaneAI/catalyst/pull/3571)

* The `merge-ppr-ppm` and `commute-ppr` passes no longer rewrite around a conditional `pbc.ppr` as
  though it always ran. A conditional PPR is the identity when its condition is false, so absorbing
  it into a `pbc.ppm` or commuting a Clifford PPR past a non-Clifford PPR when either is
  conditional is not valid.
  [(#3560)](https://github.com/PennyLaneAI/catalyst/pull/3560)

* Fixed memory bugs in the PBC passes.
  [(#2918)](https://github.com/PennyLaneAI/catalyst/pull/2918)

* The `resource-estimate` pass now keeps the number of control qubits in the names of the gates,
  e.g. `2C(RX)`, as `resource-analysis` does. Gates with different numbers of control qubits were
  counted together as `C(RX)`.
  [(#3484)](https://github.com/PennyLaneAI/catalyst/pull/3484)

* Fixed a bug where converting unconditional branch probabilities to per-``scf.if``
  conditional probabilities could yield values slightly above ``1.0`` due to floating-point
  rounding, which was then rejected by the ``catalyst.estimated_probability`` verifier.
  [(#3328)](https://github.com/PennyLaneAI/catalyst/pull/3328)

* `ResourceAnalysis` no longer fails on programs compiled with the `gridsynth` pass, and no
  longer counts an extra wire per decomposed rotation. The pass also reports an error for controlled
  `RZ` and `PhaseShift` gates instead of crashing.
  [(#3308)](https://github.com/PennyLaneAI/catalyst/pull/3308)

* Fixed a bug where the `ResourceAnalysis` pass only analyzed functions directly contained in
  the top-level module. Functions inside nested modules, such as kernels called through
  `catalyst.launch_kernel`, are now included in the output.
  [(#2961)](https://github.com/PennyLaneAI/catalyst/pull/2961)

* Fixed hinted while loops to be counted symbolically in `ResourceAnalysis`.
  [(#3370)](https://github.com/PennyLaneAI/catalyst/pull/3370)

* MLIR passes that recreate `scf.for`, `scf.while`, `scf.if`, and `scf.index_switch` ops
  (`ctrl-lowering`, `adjoint-lowering`, `--convert-to-value-semantics`) now preserve discardable
  attributes such as `catalyst.estimated_iterations`, `catalyst.estimated_probability`, and
  `catalyst.estimated_probabilities`, so resource analysis still sees compiler hints after those
  rewrites. This includes the upstream MLIR canonicalizer, which is now patched to preserve
  discardable attributes as well.
  [(#3288)](https://github.com/PennyLaneAI/catalyst/pull/3288)
  [(#3291)](https://github.com/PennyLaneAI/catalyst/pull/3291)
  [(#3389)](https://github.com/PennyLaneAI/catalyst/pull/3389)

* Buffers returned by internal helper functions, such as the Givens rotation helpers of
  :class:`~pennylane2.BasisRotation`, are now deallocated by the caller instead of leaking until the
  end of execution.
  [(#3491)](https://github.com/PennyLaneAI/catalyst/pull/3491)

* Buffers passed to decomposition rules, such as the wire index arrays created by decompose
  lowering, are now deallocated after the call. Before, `buffer-deallocation` treated them
  as aliases of the returned `!quantum.reg`, so they leaked until the end of execution.
  [(#3491)](https://github.com/PennyLaneAI/catalyst/pull/3491)

* With `async_qnodes=True`, buffers passed to a QNode are no longer deallocated before its
  `async.execute` completes. Their deallocations now come after the final await on the
  execute's token.
  [(#3491)](https://github.com/PennyLaneAI/catalyst/pull/3491)

* The `--convert-to-value-semantics` and `--convert-to-reference-semantics` passes no longer read
  freed memory.
  [(#3496)](https://github.com/PennyLaneAI/catalyst/pull/3496)

* Fixed a bug where a decode whose syndrome or correction is larger than the backline controller's
  `in_bytes` or `out_bytes` compiled without error. The `lower-decode-to-transport` pass now
  rejects such a decode with an error.
  [(#3456)](https://github.com/PennyLaneAI/catalyst/pull/3456)

* The `gpu_verbs` coprocessor now supports the NVIDIA GH200 with CUDA 12.4.
  [(#3467)](https://github.com/PennyLaneAI/catalyst/pull/3467)

* The `cpu_verbs` and `gpu_verbs` coprocessors no longer stall after a lost UC request. HSB's
  ring now has one slot, so the next request is served.
  [(#3468)](https://github.com/PennyLaneAI/catalyst/pull/3468)

* A :class:`~pennylane2.Backline` device with a `qec_code` no longer fails to compile circuits whose
  gates are `Operator`. The unused decomposition rules captured with the circuit are now removed
  before `convert-quantum-to-qecl`, which could not convert them.
  [(#3472)](https://github.com/PennyLaneAI/catalyst/pull/3472)

* Fixed a bug where a compiled Backline program continued with a session that does not work,
  for example echoing the controller's own message back as the reply, after a transport call or a
  coprocessor function's set-up failed. It now stops with an error naming the call that failed,
  and releases the program's transport sessions, so a later program in the same process can
  run.
  [(#3282)](https://github.com/PennyLaneAI/catalyst/pull/3282)

* The memcpy controller now rejects staging or posting a payload before its message sizes are
  committed, instead of writing into an unallocated buffer.
  [(#3281)](https://github.com/PennyLaneAI/catalyst/pull/3281)

* Fixed a bug where an executor's SSH connection multiplexing was silently disabled on macOS,
  making every remote operation pay a fresh authentication handshake. The control socket went in
  the system temp dir, which macOS puts under a per-user `/var/folders/...` path long enough to
  overrun the 104-byte `sun_path` limit on its own. Sockets now live in `~/.catalyst/cm`, created
  `0700`, which is both short enough and reachable only by its owner. Where no such directory can
  be made, multiplexing is skipped rather than falling back to a world-writable one.
  [(#3119)](https://github.com/PennyLaneAI/catalyst/pull/3119)

* Fixed a bug where an operator used by more than one QNode compiled with `qjit`, such as a
  shared observable, failed in every QNode after the first with
  `InvalidInputException`. JAX traces are now marked invalid once tracing finishes or raises an
  error, so PennyLane2 captures the operator again instead of reusing a tracer from an earlier
  trace.
  [(#3517)](https://github.com/PennyLaneAI/catalyst/pull/3517)

* Fixed a bug where calling a `qjit` function with a new value for an argument in `static_argnames`
  reused the program compiled for an earlier value instead of recompiling.
  [(#3544)](https://github.com/PennyLaneAI/catalyst/pull/3544)

* The `catalyst.debug.instrumentation` console output lines up in columns again, and the compiler
  now reports CPU times. Lines printed by the frontend and by the compiler use the same column
  widths, and the name column is wide enough for stage names such as
  `MLIRToLLVMDialectConversion`. The compiler's CPU time was always 0, because its
  nanosecond-to-millisecond scale factor was computed with integer division.
  [(#3510)](https://github.com/PennyLaneAI/catalyst/pull/3510)

* Subroutines with the same structure that close over different JAX arrays are no longer
  compiled as the same subroutine.
  [(#3502)](https://github.com/PennyLaneAI/catalyst/pull/3502)

* Runtime functions that take a boolean argument are now declared with `zeroext` on it. Before, a
  computed `i1`, such as a negated measurement result in the condition of a conditional Pauli
  rotation or in a `debug_assert`, could reach the runtime with undefined upper bits and be read
  as true.
  [(#3445)](https://github.com/PennyLaneAI/catalyst/pull/3445)

* The `--convert-to-value-semantics` pass now correctly handles aliasing qubit references that are
  used by multiple regions and/or operand lists on the same operation.
  [(#3404)](https://github.com/PennyLaneAI/catalyst/pull/3404)

* In the Catalyst CLI, verbose compiler messages are now written to stderr instead of stdout, so
  `--verbose` no longer contaminates IR returned through stdout.
  [(#3402)](https://github.com/PennyLaneAI/catalyst/pull/3402)

* Ahead-of-time compilation with ``target="llvmir"`` no longer links the program into a shared
  library. Calling the function still compiles it to a shared library.
  [(#3391)](https://github.com/PennyLaneAI/catalyst/pull/3391)

* Scatter ops with batching dimensions, such as those from a batched `jnp.linalg.det`, no longer
  crash `scatter-lowering`, and will instead be rejected as intended.
  In addition, to support batched scatter operations an additional pass is run in the HLO lowering
  stage to resolve the batching first.
  An additional bug is fixed in the scatter lowering that resulted in failed assertions.
  [(#3356)](https://github.com/PennyLaneAI/catalyst/pull/3356)

* Fixed the CNOT decomposition of the `ions-decomposition` pass, which did not implement a CNOT:
  it rotated the target with `RY(-π/2)` instead of `RX(-π/2)` and returned the two qubits in
  swapped order.
  [(#3277)](https://github.com/PennyLaneAI/catalyst/pull/3277)

* Fixed a bug where using `keep_intermediate=True` with `target="mlir"` resulted in an empty
  workspace folder being created and the files printed outside in the main directory.
  [(#2807)](https://github.com/PennyLaneAI/catalyst/pull/2807)

* Fixed a bug that passed incorrect SSA values to the final register deallocation when translating
  from the `qecp` to the `quantum` dialect. This bug prevented deallocation of unneeded registers
  after magic state injection.
  [(#2897)](https://github.com/PennyLaneAI/catalyst/pull/2897)

* Fixed the assembly format for `quantum.adjoint` when it has no quantum operands/results.
  [(#2938)](https://github.com/PennyLaneAI/catalyst/pull/2938)

* Fixed a performance degradation issue with `catalyst.runtime_artifacts`. It now visits module
  operations only, instead of every operation in the program.
  [(#3219)](https://github.com/PennyLaneAI/catalyst/pull/3219)

* Fixed linking of runtime artifacts under `catalyst.debug.instrumentation`, which dropped the
  libraries recorded by `runtime_call`s and devices before linking.
  [(#3438)](https://github.com/PennyLaneAI/catalyst/pull/3438)

* Fixed a bug where `debug.instrumentation` did not restore environment variables properly
  after a session ends.
  [(#3563)](https://github.com/PennyLaneAI/catalyst/pull/3563)

* Fixed a bug where `debug.instrumentation` did not restore environment variables properly
  after a session ends.
  [(#3563)](https://github.com/PennyLaneAI/catalyst/pull/3563)

* Fixed a bug where `instrument` decorator always assumed that it wraps a QJIT function.
  [(#3580)](https://github.com/PennyLaneAI/catalyst/pull/3580)

<h3>Internal changes ⚙️</h3>

* Each pass of a transform sequence has its own timer under `--mlir-timing`.
  [(#3518)](https://github.com/PennyLaneAI/catalyst/pull/3518)

* The compiler identifies an operator by a `#quantum.op_specialization` attribute, which holds its
  name, the shapes and types of its parameters, the size of each wire argument, its static data,
  an optional UID and its modifiers. Decomposition rules give their target gate and resources as
  specializations, and `decompose-lowering` matches rules to operations by specialization.
  Resource analysis counts operations by specialization, including PBC, MBQC and mid-circuit
  measurement operations. A graph op id is now only the serialized form of a specialization, the
  key of an operator in the decomposition graph and in resource results. In the frontend,
  `OpSpecialization` replaces `GraphOpID`. The compiler describes the rules it already has to the
  frontend field by field, so C++ and Python no longer need to print the same graph op ids.
  [(#3566)](https://github.com/PennyLaneAI/catalyst/pull/3566)

* Updates `catalyst.decomposition` internals to no longer use concrete dummy values and
  cuts out some unnecessary processing.
  [(#3612)](https://github.com/PennyLaneAI/catalyst/pull/3612)

* The backline tests no longer pass `bitpack` to :func:`~pennylane2.backline.decode`, which
  PennyLane2 removed, and now check that `decode` sends Catalyst's Steane decoder one byte per
  syndrome check.
  [(#3486)](https://github.com/PennyLaneAI/catalyst/pull/3486)

* A transport controller that issues its own rounds, such as `hwhs` with `pacer=hw`, now says so
  through `ControllerSession::self_paced()`, and `start_benchmark` runs it with `run_paced()`.
  [(#3463)](https://github.com/PennyLaneAI/catalyst/pull/3463)

* The `cpu_verbs` and `gpu_verbs` transport backends reach their peer through a `PeerLink`
  instead of the shared `VerbsSessionBase`. Each coprocessor is one session over its link, and
  picks the link with a new `peer=` config key.
  [(#3461)](https://github.com/PennyLaneAI/catalyst/pull/3461)

* Backline transport frames are built and read through a shared frame codec, which the `cpu_verbs`
  backends now use instead of laying out the 16 B frame themselves. The bytes on the wire are
  unchanged, and other frame layouts can now be added in one place.
  [(#3378)](https://github.com/PennyLaneAI/catalyst/pull/3378)

* The `cpu_verbs` and `gpu_verbs` transport backends share one session base for RDMA bring-up and
  the reply path, instead of `gpu_verbs` keeping its own copy. Behavior and library names are
  unchanged.
  [(#3375)](https://github.com/PennyLaneAI/catalyst/pull/3375)

* Backline transport backends are chosen from a registry instead of a fixed table. Out-of-tree
  backends register through the `catalyst.transport_backends` entry point or a
  `catalyst_transport_backends.json` manifest on `CATALYST_TRANSPORT_PATH`, with no Catalyst
  change. A backend is picked by transport, hardware, role and message size. A node can name one
  with `backend=...`. The MLIR verifier no longer restricts transport names.
  [(#3362)](https://github.com/PennyLaneAI/catalyst/pull/3362)

* The FPGA transport backends share one config parser. The VPK120 backend now reads `dev`, `gid`,
  `data_mem`, `reply_mem` and the frame keys exactly as `fpga_verbs` does, and reports a
  malformed value by naming its key. The frontend builds the entries it adds to a coprocessor's
  config from a dict.
  [(#3359)](https://github.com/PennyLaneAI/catalyst/pull/3359)

* Backline transport backends now report the transport ABI version they were built for and their
  capabilities, through `CatalystTransportAbiVersion` and `CatalystTransportQueryCaps`. The runtime
  checks these when it loads a backend: a backend built for a newer ABI, or asked for a role it
  does not provide, is refused with an error naming the cause. Backends without the symbols still
  load, limited to the 16 B frame. Load errors are now included in the error raised to the user.
  [(#3357)](https://github.com/PennyLaneAI/catalyst/pull/3357)

* Backline housekeeping ahead of the transport ABI improvement:
  - **GPU backends:** the `TRANSPORT_HIP` CMake option (`AUTO`, `ON`, `OFF`) overrides detection of
    the GPU transport backends.
  - **Demo integration tests:** these now run whenever the runtime is built with transport.
  - **Local executors:** a placement's local executors are given a port at compile time and launched
    only when the program runs. They are remembered per node, rather than written onto the frozen
    placement nodes.
  - **Executor memory:** the remote memory slab is sized by `CATALYST_REMOTE_SLAB_BYTES`.

  [(#3355)](https://github.com/PennyLaneAI/catalyst/pull/3355)

* A GPU CI workflow runs the runtime transport tests on the `single-gpu-x64` runner, gated by
  the `gpu` label.
  [(#3113)](https://github.com/PennyLaneAI/catalyst/pull/3113)

* Pull requests touching transport now run its Catch2 suites and the backline tests: CPU over a
  soft-RoCE loopback link, and CPU-to-GPU over memcpy on the GPU runner.
  [(#3074)](https://github.com/PennyLaneAI/catalyst/pull/3074)

* Catalyst now uses `AnnotatedQueue` and `QuantumScript` instead of the to-be-removed
  `QuantumTape`.
  [(#3509)](https://github.com/PennyLaneAI/catalyst/pull/3509)

* Updated `pylint` to version 4.1.3 in the development requirements and CI formatting workflow.
  [(#3459)](https://github.com/PennyLaneAI/catalyst/pull/3459)

* FuncOps with quantum dialect instructions can now always be inlined.
  [(#3420)](https://github.com/PennyLaneAI/catalyst/pull/3420)

* The `method` attribute of the Gradient dialect operations (`grad`, `value_and_grad`, `jvp`,
  `vjp`) is now an enum attribute (`#gradient<diff_method auto>`) instead of a string attribute.
  [(#3318)](https://github.com/PennyLaneAI/catalyst/pull/3318)

* QNode functions are now marked with a `quantum.kernel_entry_point` attribute in their quantum
  kernel module, which the `ResourceAnalysis` pass uses to identify the entry function.
  [(#3308)](https://github.com/PennyLaneAI/catalyst/pull/3308)

* The `ResourceAnalysis` pass now uses a single JSON serializer owned by `ResourceResult`, removing
  duplicate serialization logic. Its output is unchanged.
  [(#3007)](https://github.com/PennyLaneAI/catalyst/pull/3007)

* Integration tests for :func:`~pennylane2.analyze` have been migrated from the Catalyst frontend
  to PennyLane2.
  [(#3107)](https://github.com/PennyLaneAI/catalyst/pull/3107)

* A manually triggered workflow has been added to build a Catalyst Docker image with PennyLane2 and
  Lightning for `linux/amd64` and `linux/arm64`, and can publish it to Docker Hub as a single
  multi-arch tag. The LLVM, StableHLO and Enzyme build is cached in the registry, so rebuilds only
  recompile Catalyst.
  [(#3182)](https://github.com/PennyLaneAI/catalyst/pull/3182)

* A new `modifiers-lowering` pass reduces `quantum.ctrl` and `quantum.adjoint` regions to op-level
  modifiers by running the `ctrl-lowering` and `adjoint-lowering` rewrite patterns together under a
  single greedy driver. Each pattern defers (a match failure) while its region still holds the other
  modifier, so the greedy worklist interleaves them and resolves arbitrarily nested modifiers (e.g.
  `ctrl(adjoint(ctrl(...)))`) to a fixpoint in one pass. This replaces the manual alternation of the
  two passes in the default pipeline (functional modifiers such as `qp.adjoint(op)(...)` and
  `qp.ctrl(op, ...)` are now lowered before the transform sequence) and in the graph-decomposition
  apply fixpoint.
  [(#3257)](https://github.com/PennyLaneAI/catalyst/pull/3257)

* Added the ability to lower `None` attributes to `get_mlir_attribute_from_pyval`.
  [(#3196)](https://github.com/PennyLaneAI/catalyst/pull/3196)

* Updated calls to `GlobalPhase` to no longer use the `wires` argument.
  [(#3108)](https://github.com/PennyLaneAI/catalyst/pull/3108)

* The `--to-ppr` and `--ppm-compilation` passes now run `--symbol-dce` at the beginning, to
  eliminate unnecessary decomposition rules that might contain gates that cannot be converted to
  PPRs.
  [(#3125)](https://github.com/PennyLaneAI/catalyst/pull/3125)
  [(#3135)](https://github.com/PennyLaneAI/catalyst/pull/3135)

* The `dim` argument of the `quantum.pcphase` operation has been changed to a static integer
  attribute (previously a dynamic float operand). This allows, among other things, the decomposition
  graph to distinguish pcphase gates with different `dim` values, since they need different
  decomposition rules.
  [(#3034)](https://github.com/PennyLaneAI/catalyst/pull/3034)

* The `cond` PLxPR primitive's lowering rule no longer expects a `True` Literal for the predicate
  of the default else branch.
  [(#3018)](https://github.com/PennyLaneAI/catalyst/pull/3018)

* More conservative casting to tracer arrays in conditionals to preserve constant (static) values
  better. This can be useful for optimizations that depend on values being static.
  [(#2892)](https://github.com/PennyLaneAI/catalyst/pull/2892)

* `ResourceAnalysis` can now optionally count `DecomposableGate` operations by their full graph
  operation ID. Decomposition-rule resource generation enables this detailed mode so that resource
  annotations preserve parameter types, wire counts, static data, and operator UIDs used for graph
  matching.
  [(#3102)](https://github.com/PennyLaneAI/catalyst/pull/3102)

* The preparation of the graph solver is moved to a shared algorithm used by passes that need to use
  it.
  - The `resource-analysis` pass and `graph-decomposition` pass use the same shared logic owned
    by `ResourceAnalysis` object to forward walk through the module, and collect all operators
    encountered, and their resource counts, accounting for modifier regions (across function call
    sites as well) accurately. [(#3349)](https://github.com/PennyLaneAI/catalyst/pull/3349)

  - The preparation of inputs to the graph solver, including parsing the fixed/alt decomps, gateset,
    and collecting rule nodes are refactored into their own file, `GraphPrep.hpp/cpp`. This is to
    expose the shared logic of graph solver preparation among passes that need to use it.
    [(#3349)](https://github.com/PennyLaneAI/catalyst/pull/3349)

* A new pass `resource-estimate` has been added. It is used by :func:`~pennylane2.estimate`. This is
  a pass that does not apply decompositions; it currently loads rule definitions into the module. It
  uses `ResourceAnalysis` to gather resource counts, and `GraphPrep` to build and solve the graph to
  project those resource counts in the target gate-set for `qp.estimate(..., target=gate_set)`.
  [(#3351)](https://github.com/PennyLaneAI/catalyst/pull/3351)

* `from_plxpr` no longer depends on the `Transform.plxpr_transform` property.
  [(#3004)](https://github.com/PennyLaneAI/catalyst/pull/3004)

* Updated tests to not use the global capture toggle where possible.
  [(#2964)](https://github.com/PennyLaneAI/catalyst/pull/2964)

* The `/benchmark` GitHub comment trigger can now accept additional arguments and has been renamed
  to `!benchmark`.
  [(#2947)](https://github.com/PennyLaneAI/catalyst/pull/2947)

* The frontend now generates MLIR in reference semantics.
  [(#2663)](https://github.com/PennyLaneAI/catalyst/pull/2663)
  [(#2664)](https://github.com/PennyLaneAI/catalyst/pull/2664)
  [(#2672)](https://github.com/PennyLaneAI/catalyst/pull/2672)
  [(#2694)](https://github.com/PennyLaneAI/catalyst/pull/2694)
  [(#2717)](https://github.com/PennyLaneAI/catalyst/pull/2717)
  [(#2720)](https://github.com/PennyLaneAI/catalyst/pull/2720)
  [(#2740)](https://github.com/PennyLaneAI/catalyst/pull/2740)
  [(#2757)](https://github.com/PennyLaneAI/catalyst/pull/2757)
  [(#2781)](https://github.com/PennyLaneAI/catalyst/pull/2781)
  [(#2834)](https://github.com/PennyLaneAI/catalyst/pull/2834)
  [(#2911)](https://github.com/PennyLaneAI/catalyst/pull/2911)

* A new pass `--convert-to-reference-semantics` has been added. The pass takes in MLIR in value
  semantics `quantum` dialect, and converts them to reference semantics `qref` dialect.
  [(#2920)](https://github.com/PennyLaneAI/catalyst/pull/2920)
  [(#2930)](https://github.com/PennyLaneAI/catalyst/pull/2930)
  [(#2931)](https://github.com/PennyLaneAI/catalyst/pull/2931)
  [(#2937)](https://github.com/PennyLaneAI/catalyst/pull/2937)
  [(#2945)](https://github.com/PennyLaneAI/catalyst/pull/2945)
  [(#2948)](https://github.com/PennyLaneAI/catalyst/pull/2948)
  [(#3224)](https://github.com/PennyLaneAI/catalyst/pull/3224)
  [(#3232)](https://github.com/PennyLaneAI/catalyst/pull/3232)
  [(#3238)](https://github.com/PennyLaneAI/catalyst/pull/3238)
  [(#3341)](https://github.com/PennyLaneAI/catalyst/pull/3341)

* Removed the internal ``mlir_specs`` function, which was the old backend for counting resources.
  :func:`~pennylane2.analyze` now does this through the resource analysis pass.
  [(#2841)](https://github.com/PennyLaneAI/catalyst/pull/2841)

* Fixed ``KeyError`` in autograph when using :func:`~pennylane2.prod` as a decorator with PennyLane
  >= 0.45.
  [(#2844)](https://github.com/PennyLaneAI/catalyst/pull/2844)

* Updated RC nightly builds to read the version number from the `_version.py` file.
  [(#2797)](https://github.com/PennyLaneAI/catalyst/pull/2797)

* Fixed build failures when using clang with GCC ≤ 13 libstdc++ by replacing
  `std::views::filter`/`std::views::transform` with `std::copy_if`/`std::transform`.
  [(#2801)](https://github.com/PennyLaneAI/catalyst/pull/2801)

* A new, experimental compiler pass `convert-qecp-to-quantum` has been added to lower operations
  from the QEC Physical (`qecp`) dialect into the Quantum (`quantum`) dialect.
  [(#2822)](https://github.com/PennyLaneAI/catalyst/pull/2822)
  [(#2809)](https://github.com/PennyLaneAI/catalyst/pull/2809)
  [(#2824)](https://github.com/PennyLaneAI/catalyst/pull/2824)
  [(#2835)](https://github.com/PennyLaneAI/catalyst/pull/2835)
  [(#2839)](https://github.com/PennyLaneAI/catalyst/pull/2839)
  [(#2849)](https://github.com/PennyLaneAI/catalyst/pull/2849)
  [(#2927)](https://github.com/PennyLaneAI/catalyst/pull/2927)
  [(#2955)](https://github.com/PennyLaneAI/catalyst/pull/2955)

* The experimental compiler pass `convert-qecl-to-qecp` has been extended to lower
  transversal gate operations from the QEC Logical (`qecl`) dialect into the QEC
  Physical (`qecp`) dialect.
  [(#2776)](https://github.com/PennyLaneAI/catalyst/pull/2776)
  [(#2871)](https://github.com/PennyLaneAI/catalyst/pull/2871)
  [(#2922)](https://github.com/PennyLaneAI/catalyst/pull/2922)

* The experimental compiler pass `convert-quantum-to-qecl` has been extended to lower the
  `quantum.custom "T"` gate to the `qecl` layer as a subroutine using a magic state (or conjugate
  magic state in the case of the adjoint).
  [(#2870)](https://github.com/PennyLaneAI/catalyst/pull/2870)
  [(#2921)](https://github.com/PennyLaneAI/catalyst/pull/2921)

* The reference semantics Pauli Product Measurement operation `pbc.ref.ppm` has been added.
  [(#2773)](https://github.com/PennyLaneAI/catalyst/pull/2773)

* Part of the new, experimental QEC pipeline, the `convert-qecp-to-llvm` compiler pass has been
  added to lower operations and types in the QEC physical dialect to the LLVM dialect.
  [(#2780)](https://github.com/PennyLaneAI/catalyst/pull/2780)
  [(#2772)](https://github.com/PennyLaneAI/catalyst/pull/2772)

* The strategy to decode physical measurements in the `convert-qecl-to-qecp` pass has been updated
  to perform the decoding directly in the IR rather than offloading to a pre-compiled runtime
  function.
  [(#2813)](https://github.com/PennyLaneAI/catalyst/pull/2813)

* Resolved a bug in the QEC-cycle subroutine within the `convert-qecl-to-qecp` pass where the SSA
  values of the `scf.yield` op were incorrectly returned instead of the `scf.for` op results. Also,
  the `qec_code` pass option is now given as a `str` rather than a `QecCode` object to ensure
  compatibility with Catalyst's compiler infrastructure.
  [(#2837)](https://github.com/PennyLaneAI/catalyst/pull/2837)

* The constructors of xDSL ops that accept index attributes have been updated to ensure that the
  resulting attribute has the correct type. These ops include `quantum.{extract, insert}`,
  `qecl.{extract_block, insert_block, measure, <gates>}`, and
  `qecp.{extract_block, insert_block, extract, insert}`.
  [(#2846)](https://github.com/PennyLaneAI/catalyst/pull/2846)

* A new, experimental compiler pipeline `qec_pipeline` has been added to the `ftqc.pipelines`
  module.
  [(#2852)](https://github.com/PennyLaneAI/catalyst/pull/2852)

* The reference semantics MBQC operations have been moved from the `qref` dialect to the `mbqc`
  dialect. They are now accessible as `mbqc.ref.measure_in_basis` and `mbqc.ref.graph_state_prep`.
  [(#2829)](https://github.com/PennyLaneAI/catalyst/pull/2829)

* A new operation has been added to the Quantum dialects to represent generic and high-level
  quantum operators, including operators with frontend-specific data.
  [(#2883)](https://github.com/PennyLaneAI/catalyst/pull/2883)
  [(#2943)](https://github.com/PennyLaneAI/catalyst/pull/2943)
  [(#2951)](https://github.com/PennyLaneAI/catalyst/pull/2951)

* In order to support T gates and π/8 PPRs in the experimental QEC pipeline, the following new
  operations have been added:

  - `qecl.fabricate`, which fabricates a logical codeblock in a specified initial state (typically a
    magic state).
    [(#2865)](https://github.com/PennyLaneAI/catalyst/pull/2865)
  - `qecl.dealloc_cb`, which deallocates a single logical codeblock.
    [(#2866)](https://github.com/PennyLaneAI/catalyst/pull/2866)
  - `qecp.alloc_cb`, which allocates a single physical codeblock.
    [(#2867)](https://github.com/PennyLaneAI/catalyst/pull/2867)
  - `qecp.dealloc_cb`, which deallocates a single physical codeblock.
    [(#2867)](https://github.com/PennyLaneAI/catalyst/pull/2867)
  - `qecp.t`, which performs a T gate on a single physical qubit.
    [(#2888)](https://github.com/PennyLaneAI/catalyst/pull/2888)

* The experimental `convert-qecl-to-qecp` pass has been extended to support lowering
  `qecl.fabricate [magic]` to a subroutine that prepares a magic state through a simple,
  non-fault tolerant encoding.
  [(#2894)](https://github.com/PennyLaneAI/catalyst/pull/2894)

* The experimental QEC pipeline now supports compilation and execution of circuits that only
  include a single wire (a previously unsupported edge-case).
  [(#2897)](https://github.com/PennyLaneAI/catalyst/pull/2897)

* The experimental QEC pipeline now only generates subroutines for operations present in the
  compiled circuit, rather than generating all QEC subroutines.
  [(#2929)](https://github.com/PennyLaneAI/catalyst/pull/2929)

* The experimental QEC pipeline now supports the following control-flow operations:

  - Conditionals (`scf.if`)
    [(#2872)](https://github.com/PennyLaneAI/catalyst/pull/2872)
  - For loops (`scf.for`)
    [(#2881)](https://github.com/PennyLaneAI/catalyst/pull/2881)
  - While loops (`scf.while`)
    [(#2905)](https://github.com/PennyLaneAI/catalyst/pull/2905)

* The experimental QEC pipeline now supports programs that sample wires, where before it only
  supported sampling mid-circuit measurements.
  [(#2941)](https://github.com/PennyLaneAI/catalyst/pull/2941)

  The QEC pipeline also now supports :func:`~pennylane2.expval`, :func:`~pennylane2.var` and
  :func:`~pennylane2.probs` measurement processes when used in conjunction with the
  `measurements-from-samples` pass.
  [(#2958)](https://github.com/PennyLaneAI/catalyst/pull/2958)

* Renamed the pipeline names in the default pipeline specification (e.g.
  `quantum-compilation-pipeline`) to match the `-stage` naming convention used when invoking them
  from the command line (e.g. `quantum-compilation-stage`).
  [(#3002)](https://github.com/PennyLaneAI/catalyst/pull/3002)

* A new pass `--resolve-gate-level-adjoint` has been added. This pass now handles gate-level adjoint
  canonicalization, moving it out of the `--canonicalize` pass.
  [(#3155)](https://github.com/PennyLaneAI/catalyst/pull/3155)

* The OQD device now implements the optional `get_runtime_artifacts` to inform the compiler of its
  runtime library, `librt_OQD_capi`. This replaces the previous work-around that had the compiler
  check directly for the library and link it if present.
  [(#3303)](https://github.com/PennyLaneAI/catalyst/pull/3303)

* A generic mid-circuit measurement operator with classical results: `MeasurementOp` has been added
  to the `quantum` and `qref` dialects that support qubit and register modes, as well as static and
  dynamic data. Terminal circuit result extraction operators implement the `TerminalMeasurement`
  instead.
  [(#3439)](https://github.com/PennyLaneAI/catalyst/pull/3439)
  - :func:`~pennylane2.pauli_measure` and :class:`~pennylane2.ops.PauliMeasure` bind to
    `MeasurementOp`, and `MeasurementOp` lowers into the PBC dialect via `to_ppr` or directly into
    the `PauliMeasure` QIR instruction.
    [(#3474)](https://github.com/PennyLaneAI/catalyst/pull/3474)
  - `DecomposableGate` interface has been renamed to `DecomposableOp` interface, and does not
    inherit `QuantumGate`. It is a generic interface to register operations to the graph solver.
    `MeasurementOp` implements the `DecomposableOp` interface.
    [(#3504)](https://github.com/PennyLaneAI/catalyst/pull/3504)

* Fixed `qecl.encode` in `ConvertQecLogicalToQecPhysicalPass` to apply a
  syndrome-based Pauli-Z correction after state encoding for the Steane code. ([#3492](https://github.com/PennyLaneAI/catalyst/issues/3492))

* Separated the linking stage from `QJIT.compile()`, giving the linking stage its own function `QJIT.link()`.
  [(#3580)](https://github.com/PennyLaneAI/catalyst/pull/3580)

* Removed linking step from `compiler.run_from_ir()` and created a new function `compiler.link()` to house the linker.
  [(#3580)](https://github.com/PennyLaneAI/catalyst/pull/3580)

* Removed `self.compile_options.link` flag since compiling and linking are done separately now. Also added a QJIT attribute to store the output path of the compile stage.
  [(#3580)](https://github.com/PennyLaneAI/catalyst/pull/3580)

* Removed an assertion line in `QJIT.link()` since it is not needed.
  [(#3604)](https://github.com/PennyLaneAI/catalyst/pull/3604)

<h3>Documentation 📝</h3>

* The new [Resource Effects of Passes](https://docs.pennylane.ai/projects/catalyst/en/stable/dev/resource_effects.html)
  page explains how a pass declares its resource effect.
  [(#3520)](https://github.com/PennyLaneAI/catalyst/pull/3520)

* A broken link was removed in the [Compiler
  Core](https://docs.pennylane.ai/projects/catalyst/en/stable/modules/mlir.html) documentation page.
  The link referred to where precompiled decomposition rules were implemented, which has since been
  refactored.
  [(#2913)](https://github.com/PennyLaneAI/catalyst/pull/2913)

* The documentation for `QJIT.mlir` and `QJIT.mlir_opt` was updated with type hints and docstrings
  that better reflect the compilation-dependent nature of the properties.
  [(#2975)](https://github.com/PennyLaneAI/catalyst/pull/2975)

* The [MLIR Plugins](https://docs.pennylane.ai/projects/catalyst/en/stable/dev/plugins.html)
  documentation has been updated to fix a number of typos and formatting issues, and to improve
  overall readability.
  [(#3005)](https://github.com/PennyLaneAI/catalyst/pull/3005)

* The `transport` and `executor` dialects are now documented alongside the other Catalyst dialects.
  [(#3179)](https://github.com/PennyLaneAI/catalyst/pull/3179)
  [(#3180)](https://github.com/PennyLaneAI/catalyst/pull/3180)
  [(#3197)](https://github.com/PennyLaneAI/catalyst/pull/3197)

* A developer guide for Backline describes how heterogeneous compilation and remote execution are
  built in Catalyst: the `catalyst.backline` module attribute, the transport and executor
  dialects, the compilation pipeline, and the runtime.
  [(#3208)](https://github.com/PennyLaneAI/catalyst/pull/3208)

* The notes on which devices can execute the circuits generated by the Pauli-based computation
  passes and by `gridsynth` with `ppr_basis=True` are updated: they run on `lightning.qubit`,
  `lightning.kokkos` and `lightning.gpu` or `null.qubit` (for mock-execution).
  [(#3413)](https://github.com/PennyLaneAI/catalyst/pull/3413)

<h3>Contributors ✍️</h3>

This release contains contributions from (in alphabetical order):

Runor Agbaire,
Ali Asadi,
Astral Cai,
Joey Carter,
Yushao Chen,
Isaac De Vlugt,
Filip Dobrosavljevic,
Marcus Edwards,
Lillian Frederiksen,
Pragati Gupta,
Sengthai Heng,
David Ittah,
Harshal Janjani,
JiaRung Jian,
Jeffrey Kam,
Jacob Kitchen,
Korbinian Kottmann,
Volodymyr Kuchynskyy,
Christina Lee,
Joseph Lee,
Rylan Malarchick,
Mehrdad Malekmohammadi,
Allen Mathew,
River McCubbin,
Anton Naim Ibrahim,
Mudit Pandey,
Rahul,
Haider Sajjad,
Shuli Shu,
Nikhil Sreekumar,
Kalman Szenes,
Jaume Villasante,
Paul Haochen Wang,
David Wierichs,
Johannes Wittmann,
Jake Zaia,
Hongsheng Zheng.
