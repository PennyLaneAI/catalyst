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

def EmitGadgetsOption : Option<
    /*C++ var name=*/"emitGadgets",
    /*CLI arg name=*/"emit-gadgets",
    /*type=*/"bool",
    /*default=*/"false",
    "Wrap the ops that decompose each rotation in a `pbc.gadget` region that records the source "
    "rotation, so that `verify-pbc-gadgets` and the device can check it.">;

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

def DecomposeNonCliffordPPRPass : Pass<"decompose-non-clifford-ppr"> {
    let summary = "Decompose non-Clifford PPRotation operations to set of Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];

    let options = [DecomposeMethodOption, AvoidYMeasureOption, EmitGadgetsOption];
}

def DecomposeCliffordPPRPass : Pass<"decompose-clifford-ppr"> {
    let summary = "Decompose Clifford PPRotation operations to set of Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];

    let options = [AvoidYMeasureOption, EmitGadgetsOption];
}

def PPRToPPMPass : Pass<"ppr-to-ppm"> {
    let summary = "Convert PPRotation operations to Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];

    let options = [DecomposeMethodOption, AvoidYMeasureOption, EmitGadgetsOption];
}

def PPMCompilationPass : Pass<"ppm-compilation"> {
    let summary = "Convert CliffordT operations to Pauli Product Measurement operations.";

    let dependentDialects = [ "catalyst::pbc::PBCDialect", "scf::SCFDialect" ];

    let options = [MaxPauliSizeOption, DecomposeMethodOption, AvoidYMeasureOption, EmitGadgetsOption];
}

def VerifyPBCGadgetsPass : Pass<"verify-pbc-gadgets"> {
    let summary = "Check that each pbc.gadget implements its source rotation.";
    let description = [{
        Runs each `pbc.gadget` region on a Choi state of its data qubits, following every
        measurement outcome, and checks that every branch implements the gadget's source
        rotation exactly (within 1e-12), with every auxiliary qubit released in a product state.
        Records the result in the gadget's `verdict`: `verified`, `mismatch`, or `unchecked` when
        the region holds an op the check cannot follow. A mismatch is a warning, or an error with
        `strict`.
    }];

    let dependentDialects = [ "catalyst::pbc::PBCDialect" ];

    let options = [
        Option<"strict", "strict", "bool", /*default=*/"false",
               "Fail on a gadget that does not implement its source rotation.">
    ];
}

def DelegateFeedforwardPass : Pass<"delegate-feedforward", "mlir::ModuleOp"> {
    let summary = "Hand mid-circuit feed-forward to the device as data.";
    let description = [{
        Rewrites each quantum function so that compiled code no longer branches on measurement
        outcomes. Measurements return `!quantum.res` result handles; `scf.if` on an outcome
        becomes `quantum.predicated`; conditional PPRs and `pbc.select.ppm` become predicated
        PPRs and PPMs; i1 arithmetic on outcomes becomes `quantum.result.*` ops. A
        `quantum.delegate` marker follows the device initialization, and each handle is released
        after its last use.

        The rewrite applies to the whole function or not at all. It fails, naming the op, on any
        other use of an outcome: classical control flow, arithmetic outside the supported set,
        or an outcome returned or sampled as a value. It also fails on a call to a function that
        measures, since only the function that initializes the device is rewritten.
    }];

    let dependentDialects = [ "catalyst::quantum::QuantumDialect", "catalyst::pbc::PBCDialect" ];

    let options = [
        Option<"postselectMode", "postselect-mode", "std::string", /*default=*/"\"fill-shots\"",
               "How the device applies postselection: fill-shots or hw-like.">
    ];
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
