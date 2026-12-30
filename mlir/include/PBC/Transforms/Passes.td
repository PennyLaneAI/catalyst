// Copyright 2025-2026 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef PBC_PASSES
#define PBC_PASSES

include "mlir/Pass/PassBase.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
//                               Enums
//===----------------------------------------------------------------------===//

def DecomposeMethod : I32EnumAttr<"DecomposeMethod", "Decomposition method",
    [
        I32EnumAttrCase<"AutoCorrected", 0, "auto-corrected">,
        I32EnumAttrCase<"CliffordCorrected", 1, "clifford-corrected">,
        I32EnumAttrCase<"PauliCorrected", 2, "pauli-corrected">,
    ]> {
    let cppNamespace = "catalyst::pbc";
    let genSpecializedAttr = 0;
}

//===----------------------------------------------------------------------===//
//                               Options
//===----------------------------------------------------------------------===//

def MaxPauliSizeOption : Option<
    /*C++ var name=*/"maxPauliSize",
    /*CLI name=*/"max-pauli-size",
    /*Type=*/"size_t",
    /*Default=*/"0", // 0 means no limit
    /*Description=*/"The maximum size of the Pauli product. 0 means no limit.">;

def DecomposeMethodOption : Option<
    /*C++ var name=*/"decomposeMethod",
    /*CLI arg name=*/"decompose-method",
    /*type=*/"::catalyst::pbc::DecomposeMethod",
    /*default=*/"::catalyst::pbc::DecomposeMethod::PauliCorrected",
    "Decomposition method to use",
    [{::llvm::cl::values(
        clEnumValN(::catalyst::pbc::DecomposeMethod::AutoCorrected,
                    "auto-corrected", "Decompose using auto-corrected method."),
        clEnumValN(::catalyst::pbc::DecomposeMethod::CliffordCorrected,
                    "clifford-corrected",
                    "Decompose by injecting magic states method."),
        clEnumValN(::catalyst::pbc::DecomposeMethod::PauliCorrected,
                    "pauli-corrected",
                    "Decompose by using the pauli-corrected method.")
    )}]>;

def AvoidYMeasureOption : Option<
    /*C++ var name=*/"avoidYMeasure",
    /*CLI arg name=*/"avoid-y-measure",
    /*type=*/"bool",
    /*default=*/"false",
    "Avoid Pauli-Y measurements for Clifford rotations. Rather than performing a Pauli-Y measurement for Clifford rotations (sometimes more costly), a Y state is used instead (requires Y state preparation).">;

def OnlyDisjointQubitOption : Option<
    /*C++ var name=*/"onlyDisjointQubit",
    /*CLI arg name=*/"disjoint-qubit",
    /*type=*/"bool",
    /*default=*/"false",
    "Group ops into the same layer only when they act on disjoint qubits. "
    "By default, commuting ops on overlapping qubits may also be merged into one layer.">;

def MinOpsForCommutationBasisOption : Option<
    /*C++ var name=*/"minOpsForCommutationBasis",
    /*CLI arg name=*/"min-ops-for-commutation-basis",
    /*type=*/"size_t",
    /*default=*/"4",
    "Minimum number of operations in a layer before using the packed commutation basis.">;

//===----------------------------------------------------------------------===//
//                               Passes
//===----------------------------------------------------------------------===//

def ToPPRPass : Pass<"to-ppr"> {
    let summary = "Convert quantum dialects to the PBC dialect.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect" ];
}

def CommutePPRPass : Pass<"commute-ppr"> {
    let summary = "Commutate CliffordT operations to PPRotation operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect" ];

    let options = [MaxPauliSizeOption];
}

def MergePPRIntoPPMPass : Pass<"merge-ppr-ppm"> {
    let summary = "Absorb Clifford operations into Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect" ];

    let options = [MaxPauliSizeOption];
}

def PushSingleQubitCliffordsPass : Pass<"push-single-qubit-cliffords"> {
    let summary = "Move single-qubit Clifford PPRs towards the end of the circuit.";
    let description = [{
        This pass is intended to be used after conversion to PBC, e.g. with `to-ppr`, so that
        all operations `G` are PBC operations.

        Pushes each unconditional single-qubit Clifford PPR `C`, i.e. a `pbc.ppr` on one qubit
        with a rotation of π/2 (a Pauli) or π/4, past the next operation `G` on its qubit, by
        applying `G C = C (C^† G C)`. Since `C^† P C` is again a signed Pauli for every Pauli
        `P`, `C` passes every PPR, arbitrary-angle PPR, PPM and multiplexed PPM unchanged. Only the
        Pauli letter of `G` on the qubit of `C` changes, and a negative sign flips the rotation
        angle of a PPR or the sign of a PPM. In particular, the supports of all operations are
        preserved and `C` remains a single-qubit Clifford.

        `C` also passes `scf.for`, `scf.while`, `scf.if` and `scf.index_switch` operations that
        thread its qubit as a value. The operations on the qubit inside the regions are
        conjugated, which is valid for any number of loop iterations.

        Single-qubit Cliffords `D` left at the end of the body `V` of an `scf.for` loop with a
        static trip count `n` are moved out of the loop as `D^n` if `D` commutes with the
        operations of `V` on its qubit, since then `(D V)^n = D^n V^n`. Otherwise they stay at the
        end of the body.

        Adjacent single-qubit Clifford PPRs on the same qubit are fused into the shortest
        equivalent sequence of at most two PPRs, if that is shorter, with a `quantum.gphase`
        for the global phase. These phases can be merged with `combine-global-phases`.

        A Clifford stops at an operation it cannot pass, such as a gate that is not a PBC
        operation, or the end of the block. If its qubit is then only read by terminal
        measurement processes or discarded, the Clifford is removed: Pauli observables `P` in
        expectation values and variances are replaced by `C^† P C`, negating expectation values
        if needed, and computational basis probabilities, samples and counts are unchanged if `C`
        is diagonal. Discarding means deallocating the qubit, or inserting it into a register
        that is afterwards only deallocated or used for qubits at other static indices. Qubits
        are only discarded in `quantum.node` functions and outside of `quantum.ctrl` regions,
        because a controlled Clifford entangles its qubit with the controls.
    }];

    let dependentDialects = [
        "catalyst::pbc::PBCDialect",
        "catalyst::quantum::QuantumDialect",
        "arith::ArithDialect",
    ];
}

def DecomposeNonCliffordPPRPass : Pass<"decompose-non-clifford-ppr"> {
    let summary = "Decompose non-Clifford PPRotation operations to set of Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];

    let options = [DecomposeMethodOption, AvoidYMeasureOption];
}

def DecomposeCliffordPPRPass : Pass<"decompose-clifford-ppr"> {
    let summary = "Decompose Clifford PPRotation operations to set of Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];

    let options = [AvoidYMeasureOption];
}

def PPRToPPMPass : Pass<"ppr-to-ppm"> {
    let summary = "Convert PPRotation operations to Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];

    let options = [DecomposeMethodOption, AvoidYMeasureOption];
}

def PPMCompilationPass : Pass<"ppm-compilation"> {
    let summary = "Convert CliffordT operations to Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];

    let options = [MaxPauliSizeOption, DecomposeMethodOption, AvoidYMeasureOption];
}

def PartitionLayersPass : Pass<"partition-layers"> {
    let summary = "Partition layers of Pauli Product Measurement operations.";

    let options = [OnlyDisjointQubitOption, MinOpsForCommutationBasisOption];
}

def TLayerReductionPass : Pass<"reduce-t-depth"> {
    let summary = "Reduce T layers to PPR operations.";
}

def PPRToMBQCPass : Pass<"ppr-to-mbqc"> {
    let summary = "Convert PPR/PPM operations to MBQC operations.";
}

def DecomposeArbitraryPPRPass : Pass<"decompose-arbitrary-ppr"> {
    let summary = "Decompose an arbitrary angle PPR into a collection of PPRs, PPMs and a single-qubit arbitrary PPR in the Z basis.";
}

def UnrollConditionalPPRPPMPass : Pass<"unroll-conditional-ppr-ppm"> {
    let summary = "Lower conditional PPR/PPM operations into normal PPR/PPM using scf conditional dialect.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];
}

def CollapseConditionalPPRPass : Pass<"pbc-ref-collapse-if-ppr"> {
    let summary = "Collapse scf.if on pi/2 rotations into their inline form (ref sem only)";
    let description = [{
        Replaces each `scf.if` without results whose branches only contain pi/2 `pbc.ref.ppr`
        operations, uncontrolled global phases and operations without memory effects with the
        contents of its branches:

        - The PPR operations become conditional on the branch condition (negated in the else
          branch), and-ed with their own condition, if any.
        - The global phases are dropped: a phase applied under a classical condition is global
          within each outcome.
        - The other operations are hoisted.

        Nested branches collapse from the inside out.

        For example:

        ```mlir
        %m = pbc.ref.ppm ["Z"] %q0 : i1
        scf.if %m {
            pbc.ref.ppr ["X"](2) %q1
        } else {
            pbc.ref.ppr ["Z"](2) %q1
        }
        ```

        becomes:

        ```mlir
        %m = pbc.ref.ppm ["Z"] %q0 : i1
        pbc.ref.ppr ["X"](2) %q1 cond(%m)
        %true = arith.constant true
        %not_m = arith.xori %m, %true : i1
        pbc.ref.ppr ["Z"](2) %q1 cond(%not_m)
        ```
    }];

    let dependentDialects = [ "mlir::arith::ArithDialect" ];
}

def LowerPBCInitOpsPass : Pass<"lower-pbc-init-ops"> {
    let summary = "Lower PBC initialization ops (prepare, fabricate) to quantum dialect op (set_basis_state).";

    let dependentDialects = [ "catalyst::pbc::PBCDialect"];
}

def PBCConversionPass : Pass<"convert-pbc-to-llvm"> {
    let summary = "Perform a dialect conversion from PBC to LLVM";

    let dependentDialects = [
       "mlir::LLVM::LLVMDialect",
       "catalyst::quantum::QuantumDialect",
    ];
}

#endif // PBC_PASSES
