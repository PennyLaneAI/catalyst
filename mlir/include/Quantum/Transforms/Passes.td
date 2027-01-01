// Copyright 2023 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef QUANTUM_PASSES
#define QUANTUM_PASSES

include "mlir/Pass/PassBase.td"
include "mlir/IR/EnumAttr.td"

def GridsynthMethod : I32EnumAttr<"GridsynthMethod", "Synthesis method of the gridsynth pass",
    [
        I32EnumAttrCase<"Deterministic", 0, "deterministic">,
        I32EnumAttrCase<"Mixed", 1, "mixed">,
        I32EnumAttrCase<"MixedFallback", 2, "mixed-fallback">,
    ]> {
    let cppNamespace = "catalyst::quantum";
    let genSpecializedAttr = 0;
}

def QuantumConversionPass : Pass<"convert-quantum-to-llvm"> {
    let summary = "Perform a dialect conversion from Quantum to LLVM (QIR).";

    let options = [
        Option<
            "useArrayBackedRegisters",
            "use-array-backed-registers",
            "bool",
            default="false",
            desc="Use the array-backed-registers conversion pattern for quantum.insert ops."
        >
    ];

    let dependentDialects = ["LLVM::LLVMDialect"];
}

def ReferenceSemanticsConversionPass : Pass<"convert-to-reference-semantics"> {
    let summary = "Convert to reference semantics quantum dialect";

    let dependentDialects = [
       "catalyst::qref::QRefDialect"
    ];
}

def EmitCatalystPyInterfacePass : Pass<"emit-catalyst-py-interface"> {
    let summary = "Emit catalyst python's default interface.";

    let dependentDialects = ["LLVM::LLVMDialect"];
}

def CopyGlobalMemRefPass : Pass<"cp-global-memref"> {
    let summary = "Copy global memrefs before returning from C interface.";

    let dependentDialects = [
        "memref::MemRefDialect",
        "func::FuncDialect",
        "scf::SCFDialect",
        "LLVM::LLVMDialect"
    ];
}

def AdjointLoweringPass : Pass<"adjoint-lowering"> {
    let summary = "Lower adjoint regions containing a single quantum operations.";

    let dependentDialects = [
        "catalyst::CatalystDialect",
        "index::IndexDialect",
        "tensor::TensorDialect",
        "complex::ComplexDialect",
        "scf::SCFDialect"
    ];
}

def ResolveGateLevelAdjoint : Pass<"resolve-gate-level-adjoint"> {
    let summary = "Applies canonicalization patterns for adjoint quantum operations.";
}

def CtrlLoweringPass : Pass<"ctrl-lowering"> {
    let summary = "Lower ctrl regions by distributing the controls over the enclosed operations.";

    let dependentDialects = ["scf::SCFDialect"];
}

def ModifiersLoweringPass : Pass<"modifiers-lowering"> {
    let summary = "Lower quantum.ctrl and quantum.adjoint regions to op-level modifiers.";

    let description = [{
        Runs the ctrl-lowering and adjoint-lowering rewrite patterns together under a single greedy
        driver until a fixed point. This allows arbitrarily nested control and adjoint regions to be
        resolved. Each pattern defers (returns a match failure) while its region still contains the
        other modifier, so the greedy worklist naturally interleaves them: an inner adjoint region is
        reduced, then the enclosing control lowers on a re-try, and vice versa. This reaches the same
        fixed point as manually alternating the standalone ctrl-lowering and adjoint-lowering passes,
        in a single pass and regardless of nesting depth or order.
    }];

    let dependentDialects = [
        "catalyst::CatalystDialect",
        "index::IndexDialect",
        "tensor::TensorDialect",
        "complex::ComplexDialect",
        "scf::SCFDialect"
    ];
}

def RemoveGlobalPhasesPass : Pass<"remove-global-phases"> {
    let summary = "Remove global phases by deleting phase operations without control wires.";
}

def SplitMultipleTapesPass : Pass<"split-multiple-tapes"> {
    let summary = "Given a qnode containing multiple tapes, split each tape into its own function.";
}

def SplitNonCommutingPass : Pass<"split-non-commuting", "mlir::ModuleOp"> {
    let summary = "Split quantum functions non-commuting observables into multiple executions.";

    let options = [
        Option<
            "groupingStrategy",
            "grouping-strategy",
            "std::string",
            /*default=*/"\"\"",
            "Grouping strategy for observables. "
            "\"\" (default) assigns each observable its own group. "
            "\"wires\" groups observables on non-overlapping wires."
        >
    ];

    let dependentDialects = ["arith::ArithDialect"];
}

def SplitToSingleTermsPass : Pass<"split-to-single-terms", "mlir::ModuleOp"> {
    let summary = "Split quantum functions into single-term observables.";
}

// ----- Quantum circuit transformation passes begin ----- //
// For example, automatic compiler peephole opts, etc.

def IonsDecompositionPass : Pass<"ions-decomposition"> {
    let summary = "Decompose the gates to the set {RX, RY, MS}";
}

def CancelInversesPass : Pass<"cancel-inverses"> {
    let summary = "Perform removal of chained operations that are inverses.";
}

def GridsynthPass : Pass<"gridsynth"> {
    let summary = "Perform Ross-Selinger/Gridsynth decomposition.";
    let description = [{
        Discretizes single-qubit RZ and PhaseShift gates, and PPR-Z rotations with an arbitrary
        angle, at execution time. The pass fails on controlled RZ and PhaseShift gates, which need
        to be decomposed into single-qubit rotations first.

        With `method=mixed-fallback`, each rotation allocates an ancilla qubit, measures it and
        releases it, and applies the fallback sequence inside an `scf.if` on the measurement
        result.
    }];

    let options = [Option<
        /*C++ var name=*/"epsilon",
        /*CLI name=*/"epsilon",
        /*Type=*/"double",
        /*Default=*/"1e-4",
        /*Description=*/"Maximum error tolerance for per-gate discretization.">,
        Option<
        /*C++ var name=*/"pprBasis",
        /*CLI name=*/"ppr-basis",
        /*Type=*/"bool",
        /*Default=*/"false",
        /*Description=*/desc="Whether to decompose into the PPR basis set instead of the standard Clifford+T basis set.">,
        Option<
        /*C++ var name=*/"method",
        /*CLI name=*/"method",
        /*Type=*/"::catalyst::quantum::GridsynthMethod",
        /*Default=*/"::catalyst::quantum::GridsynthMethod::Deterministic",
        /*Description=*/desc="Synthesis method. 'mixed' and 'mixed-fallback' are cheaper but match the accuracy of 'deterministic' only on average over samples.",
        /*Additional flags=*/additionalFlags=[{::llvm::cl::values(
            clEnumValN(::catalyst::quantum::GridsynthMethod::Deterministic, "deterministic",
                       "A single Ross-Selinger sequence per rotation."),
            clEnumValN(::catalyst::quantum::GridsynthMethod::Mixed, "mixed",
                       "A probabilistic mixture of Ross-Selinger sequences for under- and over-rotations."),
            clEnumValN(::catalyst::quantum::GridsynthMethod::MixedFallback, "mixed-fallback",
                       "A probabilistic mixture of projective rotations on an ancilla, with a mixed fallback on failure.")
        )}]>,];

        let dependentDialects = [
        "memref::MemRefDialect",
        "scf::SCFDialect",
        "catalyst::pbc::PBCDialect",
    ];
}

def MergeRotationsPass : Pass<"merge-rotations"> {
    let summary = "Perform merging of chained rotation gates about the same axis.";

    let dependentDialects = ["math::MathDialect"];
}

def GraphDecompositionPass : Pass<"graph-decomposition", "mlir::ModuleOp"> {
    let summary = "Decompose gates using an MLIR-native graph-based framework.";

    let options = [
        ListOption<
            /*C++ name*/"targetGateSetOption",
            /*CLI name*/"gate-set",
            /*Type*/"std::string",
            /*Description*/"The accepted gates to decompose to.">,
        ListOption<
            /*C++ name*/"fixedDecompsOption",
            /*CLI name*/"fixed-decomps",
            /*Type*/"std::string",
            /*Description*/"Maps an operator to a decomposition rule that will be applied.">,
        ListOption<
            /*C++ name*/"excludeDecompsOption",
            /*CLI name*/"exclude-decomps",
            /*Type*/"std::string",
            /*Description*/
            "Maps an operator to a list of decomposition rules to exclude from the graph."
            " The rules remain available for subsequent passes.">,
        Option<
            /*C++ name*/"bytecodeRulesFile",
            /*CLI name*/"bytecode-rules",
            /*Type*/"std::string",
            /*Default*/[{ "" }],
            /*Description*/"A path to a bytecode file of compiled decomposition rules.">,
        Option<
            /*C++ name*/"libQPDPath",
            /*CLI name*/"libQPD-path",
            /*Type*/"std::string",
            /*Default*/[{ "" }],
            /*Description*/"A path to the QuantumPythonDecompositions dynamic library.">,
        Option<
            /*C++ name*/"libpythonPath",
            /*CLI name*/"libpython-path",
            /*Type*/"std::string",
            /*Default*/[{ "" }],
            /*Description*/"A path to the python shared library.">,
        Option<
            /*C++ name*/"verboseOption",
            /*CLI name*/"verbose",
            /*Type*/"bool",
            /*Default*/[{ false }],
            /*Description*/"Print the decomposition rule chosen for each operator to stderr.">,
        Option<
            /*C++ name*/"inlineRuleBody",
            /*CLI name*/"inline-rule-body",
            /*Type*/"bool",
            /*Default*/[{ false }],
            /*Description*/"Whether to inline the rule body. Defaults to false.">
    ];

    let dependentDialects = [
        "memref::MemRefDialect",
        "func::FuncDialect",
        "scf::SCFDialect",
        "LLVM::LLVMDialect",
        "stablehlo::StablehloDialect",
        "tensor::TensorDialect",
        "catalyst::CatalystDialect",
        "catalyst::qref::QRefDialect",
        "catalyst::pbc::PBCDialect",
        "catalyst::mbqc::MBQCDialect",
    ];
}

def ResourceEstimatePass : Pass<"resource-estimate", "mlir::ModuleOp"> {
    let summary = "Estimate resources by projecting gate counts onto a target gate set.";
    let description = [{
        Leaves the module unchanged. Runs resource analysis to collect the operator
        specializations reached from the entry function, then solves the decomposition graph for
        the target gate set like `graph-decomposition`, without applying the chosen rules. Reports
        the resources of the program that `graph-decomposition` would produce: in each function's
        resources (including modifier contexts such as `A_foo` and `2C_foo`), every gate is
        counted as a call to the function of its chosen rule, named `<rule>(<specialization>)`,
        whose resources are the basis gates of the rule and the calls to the functions of the rules
        of its other operators. Other operations, function calls, measurements, classical
        instructions and qubit counts are unchanged.

        Operations are counted by the name and number of wires of their specialization. The
        operations outside the decomposition graph, such as Pauli product rotations, keep their
        detailed names, e.g. `PPR-pi/4[X,Z]`.

        Usage:
            quantum-opt input.mlir -resource-estimate='output-json=True gate-set=RX=1.0,RZ=1.0'
    }];

    let options = [
        Option<
            /*C++ var name=*/"outputJson",
            /*CLI arg name=*/"output-json",
            /*type=*/"bool",
            /*default=*/"false",
            /*description=*/"Output resource counts as JSON. Prints to stdout unless output-fname is set"
        >,
        Option<
            /*C++ var name=*/"outputFname",
            /*CLI arg name=*/"output-fname",
            /*type=*/"std::string",
            /*default=*/"",
            /*description=*/"The filename to save the output JSON to (only when output-json is true)"
        >,
        ListOption<
            /*C++ name*/"targetGateSetOption",
            /*CLI name*/"gate-set",
            /*Type*/"std::string",
            /*Description*/"The accepted gates to decompose to.">,
        ListOption<
            /*C++ name*/"fixedDecompsOption",
            /*CLI name*/"fixed-decomps",
            /*Type*/"std::string",
            /*Description*/"Maps an operator to a decomposition rule that will be applied.">,
        ListOption<
            /*C++ name*/"excludeDecompsOption",
            /*CLI name*/"exclude-decomps",
            /*Type*/"std::string",
            /*Description*/
            "Maps an operator to a list of decomposition rules to exclude from the graph."
            " The rules remain available for subsequent passes.">,
        Option<
            /*C++ name*/"bytecodeRulesFile",
            /*CLI name*/"bytecode-rules",
            /*Type*/"std::string",
            /*Default*/[{ "" }],
            /*Description*/"A path to a bytecode file of compiled decomposition rules.">,
        Option<
            /*C++ name*/"libQPDPath",
            /*CLI name*/"libQPD-path",
            /*Type*/"std::string",
            /*Default*/[{ "" }],
            /*Description*/"A path to the QuantumPythonDecompositions dynamic library.">,
        Option<
            /*C++ name*/"libpythonPath",
            /*CLI name*/"libpython-path",
            /*Type*/"std::string",
            /*Default*/[{ "" }],
            /*Description*/"A path to the python shared library.">,
        Option<
            /*C++ name*/"verboseOption",
            /*CLI name*/"verbose",
            /*Type*/"bool",
            /*Default*/[{ false }],
            /*Description*/"Print the decomposition rule chosen for each operator to stderr.">
    ];

    let dependentDialects = [
        "memref::MemRefDialect",
        "func::FuncDialect",
        "scf::SCFDialect",
        "LLVM::LLVMDialect",
        "stablehlo::StablehloDialect",
        "tensor::TensorDialect",
        "catalyst::CatalystDialect",
        "catalyst::qref::QRefDialect",
        "catalyst::pbc::PBCDialect",
        "catalyst::mbqc::MBQCDialect",
    ];
}

def EstimateTransformSequencePass : Pass<"estimate-transform-sequence", "mlir::ModuleOp"> {
    let summary = "Estimate the resources after each pass of the transform sequence, without running it.";
    let description = [{
        Reads the `transform.apply_registered_pass` ops of the transform sequence in the module,
        as `apply-transform-sequence` would apply them, but runs none of the passes. The resources
        of the program are analyzed once, as `resource-analysis` does, and are level 0.

        A `graph-decomposition` pass of the sequence is estimated with its own options (gate set,
        fixed and excluded rules): its chosen rules are projected onto the resources of the level
        before it, as `resource-estimate` does. Every other pass is replaced by the resource effect
        registered for it in `ResourceEffectRegistry`, configured with the options of the op. A
        pass without a resource effect is assumed not to change the resources, with a warning,
        unless `allow-unknown-passes` is false, which makes it an error.

        The operations are counted by operator specialization, and the resource effects rewrite
        those counts, so that a later decomposition can be projected. The specializations that an
        effect adds are decomposed as those of the program: their rules come from the module, the
        rule library, or are traced on demand. The counts by name, in `quantum_operations`, follow
        from the specializations.

        Writes a JSON list with one entry per level, each with the `level`, the `pass` that ends
        at it (null for level 0), whether that pass is an `unknown_pass` without a resource effect,
        and the `resources` of each function. Level 0 is the program before the transform
        sequence, and level `i` the program after its `i`-th pass.

        Usage:
            quantum-opt input.mlir -estimate-transform-sequence='output-fname=out.json'
    }];

    let options = [
        Option<
            /*C++ name*/"outputFname",
            /*CLI name*/"output-fname",
            /*Type*/"std::string",
            /*Default*/[{ "" }],
            /*Description*/"The file to write the levels to. Prints to stdout if empty.">,
        Option<
            /*C++ name*/"allowUnknownPasses",
            /*CLI name*/"allow-unknown-passes",
            /*Type*/"bool",
            /*Default*/[{ true }],
            /*Description*/"Assume, with a warning, that a pass without a resource effect does "
                           "not change the resources, instead of failing.">,
        Option<
            /*C++ name*/"detailedOperations",
            /*CLI name*/"detailed-operations",
            /*Type*/"bool",
            /*Default*/[{ false }],
            /*Description*/"Also write the operations of each level by operator specialization, "
                           "under `quantum_operations_detailed`.">
    ];

    let dependentDialects = [
        "memref::MemRefDialect",
        "func::FuncDialect",
        "scf::SCFDialect",
        "LLVM::LLVMDialect",
        "stablehlo::StablehloDialect",
        "tensor::TensorDialect",
        "catalyst::CatalystDialect",
        "catalyst::qref::QRefDialect",
        "catalyst::pbc::PBCDialect",
        "catalyst::mbqc::MBQCDialect",
    ];
}

def ResolveStatePrepOperatorPass : Pass<"resolve-state-prep-operator"> {
    let summary = "Replace all quantum.operator ops of StatePrep/BasisState to equivalent quantum.set_state/set_basis_state operations ";
}

def DisentangleCNOTPass : Pass<"disentangle-cnot"> {
    let summary = "Replace a CNOT gate with two single qubit gates whenever possible.";

    let options = [
    Option<"EmitFSMStateRemark", "emit-FSM-state-remark",
           "bool", /*default=*/"false",
           "Whether to emit the state analysis result from the simple states propagation FSM onto the gate operations.">,
    ];
}

def DisentangleSWAPPass : Pass<"disentangle-swap"> {
    let summary = "Replace a SWAP gate with single qubit gates and a shorter SWAPZ gates whenever possible.";

    let options = [
    Option<"EmitFSMStateRemark", "emit-FSM-state-remark",
           "bool", /*default=*/"false",
           "Whether to emit the state analysis result from the simple states propagation FSM onto the gate operations.">,
    ];
}

def LoopBoundaryOptimizationPass : Pass<"loop-boundary"> {
    let summary = "Perform loop boundary optimization to eliminate the redundancy of operations on loop boundary.";
}

def DynamicOneShotPass : Pass<"dynamic-one-shot", "mlir::ModuleOp"> {
    let summary = "Apply the dynamic one-shot transform.";

    let dependentDialects = [
        "index::IndexDialect",
        "tensor::TensorDialect",
        "scf::SCFDialect",
        "stablehlo::StablehloDialect"
    ];
}

def CombineGlobalPhasesPass : Pass<"combine-global-phases", "mlir::ModuleOp"> {
    let summary = "Scope-wise merging of global phase operators (safe).";
}

// ----- Quantum circuit transformation passes end ----- //

#endif // QUANTUM_PASSES
