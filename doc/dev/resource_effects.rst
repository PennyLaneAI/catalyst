Resource Effects of Passes
##########################

The ``estimate-transform-sequence`` pass estimates the resources of a program after each pass of
its transform sequence, without running the passes. It analyzes the program once with the resource
analysis, then updates the resources with the *resource effect* of each pass, in order. A pass
without a resource effect is assumed not to change the resources, with a warning, and its level is
marked as an ``unknown_pass``, which ``qp.estimate`` reports to the user. With
``allow-unknown-passes=false``, it stops the estimate with an error instead.

A resource effect is declared in C++, next to the pass, in ``Catalyst/Analysis/ResourceEffect.h``.

What an effect updates
======================

An effect updates the ``ResourceResult`` of one function at a time, as the resource analysis
computes it:

- ``detailedOperations`` counts each operation by its operator specialization
  (``#quantum.op_specialization``): its name, the types of its parameters, its number of wires, its
  static data, such as a Pauli word, and its modifiers. For example, ``pbc.ppr ["X", "Z"](8)`` is
  ``PPR-pi/8`` on 2 wires with ``pauli_word = "XZ"``, and an adjoint ``S`` is ``S`` on 1 wire with
  the ``adjoint`` modifier.
- ``observedSpecializations`` holds the specializations of the decomposable ops, which a later
  ``graph-decomposition`` decomposes.
- ``numAllocQubits`` counts the qubits that the function allocates.

The counts by name, number of wires and number of parameters, in ``operations``, follow from the
specializations, and are recomputed after each effect by the kinds of effects below.
``getGateSpecialization``, ``getGlobalPhaseSpecialization`` and ``getPauliSpecialization`` build the
specializations of the operations that passes commonly add.

Loop bodies and callees are functions of their own, weighted by their number of calls when the
functions are combined, so an effect never multiplies by a trip count. Counts may be expected
values, from hints or from the effects of earlier passes. Classical instructions are not updated.

A later ``graph-decomposition`` is projected onto the resources by their specializations, as it is
onto the program: it decomposes the decomposable operations that the effects keep or add, with the
rules of the module, of the rule library or traced on demand, and keeps the others.

Kinds of effects
================

.. list-table::
    :header-rows: 1

    * - Kind
      - For a pass that
      - Examples
    * - ``makeIdentityEffect()``
      - changes nothing the resource analysis counts
      - ``symbol-dce``
    * - ``makeSubstitutionEffect(rule)``
      - replaces each operation independently of the others
      - ``to-ppr``, ``ppr-to-ppm``, ``gridsynth``
    * - ``makeTransferEffect(transfer)``
      - needs the resources of a whole function, but not their order
      - ``combine-global-phases``

A pass whose result depends on the order of its operations, such as ``cancel-inverses``, cannot
declare an effect yet.

Substitution
------------

A substitution rule is called once per distinct specialization of each function. It returns
``std::nullopt`` to keep the operation, or the operations that replace one of it, each with its
count and whether it is the operation of a decomposable op. ``numAllocQubits`` qubits are allocated
for each replaced operation. The effect of ``ppr-to-ppm``, in
``mlir/lib/PBC/Transforms/ppr_to_ppm.cpp``:

.. code-block:: cpp

    static std::optional<Substitution> getPPRToPPMSubstitution(quantum::OpSpecializationAttr ppr,
                                                               const Pass &) {
        StringRef name = ppr.getName().getValue();
        auto pauliWord = ppr.getStaticData().getAs<StringAttr>("pauli_word");
        if ((name != "PPR-pi/8" && name != "PPR-pi/4") || !pauliWord) {
            return std::nullopt;
        }
        ...
        Substitution substitution{
            {op(getPauliSpecialization(ctx, "PPM",
                                       (pauliWord.getValue() + (piOverEight ? "Z" : "Y")).str())),
             op(getPauliSpecialization(ctx, "PPR-pi/2", pauliWord.getValue()))},
            /*numAllocQubits=*/1};
        ...
    }

Transfer
--------

A transfer function updates the specializations of a function in place. The effect of
``combine-global-phases``, in ``mlir/lib/Quantum/Transforms/merge_global_phase.cpp``, merges the
uncontrolled global phases of a function into one:

.. code-block:: cpp

    static void combineGlobalPhaseResources(ResourceResult &function, const Pass &) {
        ...
        if (numPhases <= 1) {
            return;
        }
        for (auto &[specialization, count] : function.detailedOperations) {
            if (isUncontrolledPhase(specialization)) {
                count = 0;
            }
        }
        OpSpecializationAttr phase = getGlobalPhaseSpecialization(ctx);
        function.detailedOperations[phase] = 1;
        function.observedSpecializations.insert(phase);
    }

Pass options
============

An effect receives the pass created from the pass registry, configured with the options of its
``transform.apply_registered_pass`` op. The pass options are protected members of the generated
base class, so the pass exposes what its effect needs through a member function. The second
argument of ``makeSubstitutionEffect`` and ``makeTransferEffect`` verifies the options once per
pass, and emits an error for options the effect does not support:

.. code-block:: cpp

    struct PPRToPPMPass : public impl::PPRToPPMPassBase<PPRToPPMPass> {
        ...
        LogicalResult verifyResourceEffect(Location loc) const {
            if (decomposeMethod != DecomposeMethod::PauliCorrected || avoidYMeasure) {
                return emitError(loc, "...");
            }
            return success();
        }
    };

    ... makeSubstitutionEffect(getPPRToPPMSubstitution, [](const Pass &pass, Location loc) {
        return static_cast<const PPRToPPMPass &>(pass).verifyResourceEffect(loc);
    });

An effect should read the same tables as its pass, so that the two stay in sync. The effect of
``gridsynth`` uses the case tables and loop hints of the pass's patterns.

Registration
============

Each effect has a registration function next to its pass, guarded to run once and declared in the
``Passes.h`` header of its dialect:

.. code-block:: cpp

    void registerPPRToPPMResourceEffect() {
        [[maybe_unused]] static const bool once = [] {
            ResourceEffectRegistry::get().add("ppr-to-ppm", makeSubstitutionEffect(...));
            return true;
        }();
    }

The registry is keyed by the pass argument. Add the function to ``registerAllResourceEffects()``
in ``mlir/include/RegisterAllPasses.h``, which ``catalyst`` and ``quantum-opt`` call.

Testing
=======

Test an effect against its pass: run the pass followed by ``resource-analysis``, and
``estimate-transform-sequence``, on the same input with the same checks. The input holds the
transform sequence with the pass, which the first run does not read. The checks of the second run
start at the level of the pass:

.. code-block:: mlir

    // RUN: quantum-opt --ppr-to-ppm --resource-analysis=output-json %s -o /dev/null | FileCheck %s
    // RUN: quantum-opt --estimate-transform-sequence %s -o /dev/null | FileCheck %s --check-prefixes=ESTIMATE,CHECK

    // ESTIMATE:    "pass": "ppr-to-ppm"
    // CHECK:       "circuit": {
    // CHECK:         "quantum_operations": {
    // ...

Run both again with the ``detailed-operations`` option of ``resource-analysis`` and
``estimate-transform-sequence`` to check the specializations, such as the Pauli words of the PPRs.
See ``mlir/test/PBC/PPRToPPMResourceEffect.mlir`` and the other ``*ResourceEffect.mlir`` tests.
