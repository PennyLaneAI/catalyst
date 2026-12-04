// Copyright 2026 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <map>
#include <optional>
#include <string>
#include <utility>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/JSON.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"

#include "Catalyst/Analysis/ResourceResultExtension.h"

#include <llvm/ADT/StringRef.h>

namespace catalyst {

enum class MergeMethod { Sum, Max, Min };

// How two results relate in time when merged.
//   Sequential:  `other` runs after what `this` already holds (e.g. a branch folded back into the
//                enclosing function)
//   Alternative: `other` and `this` are mutually exclusive paths.
enum class Composition { Sequential, Alternative };

// All qubit-count state of a single function / loop body.
//
// `numAlloc` and `numArg` are cumulative counts. `live`, `maxWires` and `wiresAtCall` track
// concurrently live wires, always relative to the entry of the function / body they belong to.
struct QubitUsage {
    // cumulative qubits from alloc interface ops
    double numAlloc = 0;

    // qubits from !quantum.bit, qref.bit and qref.reg<{static}> function arguments (entry function
    // only)
    int64_t numArg = 0;

    // total qubits (allocated + argument)
    double total() const { return numAlloc + numArg; }

    // allocations minus deallocations seen so far
    int64_t live = 0;

    // max of `live` over the lifetime of the function / loop body
    int64_t maxWires = 0;

    // callee name -> max of `live` over its call sites (callee's own wires not included)
    llvm::StringMap<int64_t> wiresAtCall;

    // effect of allocation to QubitUsage
    void allocate(uint64_t n);

    // effect of deallocation to QubitUsage
    void release(uint64_t n);

    // Keep track of the maximum live qubits at each call site
    void recordCall(llvm::StringRef callee);

    // Handle tracking of qubit usage when merging ResourceResults corresponding to different regions
    void mergeWith(const QubitUsage &other, MergeMethod method, Composition composition);

    // Multiply only cumulative counts in QubitUsage by scalar
    void multiplyBy(double scalar);
};

// ResourceResult holds the resource counts for a single function.
// It mirrors the Python-side ResourcesResult from specs_collector.py.
struct ResourceResult {
    // method for merging two ResourceResult values
    using MergeMethod = catalyst::MergeMethod;

    // quantum, qref, pbc, mbqc operations are stored
    // as a map from operation name to a map of
    // name -> ((numWires, numParams) -> count)
    llvm::StringMap<llvm::DenseMap<std::pair<int, int>, double>> operations;

    // Per-GOID resource counts
    llvm::StringMap<double> detailedOperations;

    // Set of GOIDs observed under this result when `collectDetailedOperations` is
    // enabled. Accounts for dynamic-trip loops.
    llvm::StringSet<> observedGraphOpIds;

    // Modifier region contexts under which this (real) function should be
    // analyzed when `collectDetailedOperations` is enabled, mapped to the
    // deterministic modifier-context func name (`foo`, `A_foo`, `2C_A_foo`, …).
    std::map<std::pair<bool, unsigned>, std::string> modifierContexts;

    llvm::StringMap<double> measurements;

    llvm::StringMap<double> classicalInstructions;

    llvm::StringMap<double> functionCalls;

    // Recursive calls are counted, but their callee resources must not be expanded.
    llvm::StringSet<> unexpandedFunctionCalls;

    // `dyn_for_loop_<N>` / `dyn_while_loop_<N>` -> stable hash id for that loop op (not a trip
    // count). Ignored by `multiplyBy`; `mergeWith` mints a fresh id on key conflicts.
    llvm::StringMap<uint64_t> varFunctionCalls;

    // from quantum.device op
    std::string deviceName;

    // whether this function carries the `quantum.node` attribute
    bool isQnode = false;

    // whether the function contains conditional control flow (scf.if / scf.index_switch)
    // without resource hints
    bool hasBranches = false;

    // whether any loop has a trip count that could not be statically resolved
    bool hasDynLoop = false;

    // If this is true, detailedOperations is included during serialization, otherwise it is
    // omitted.
    bool collectDetailedOperations = false;

    // Set when quantum.device is present: true if {auto_qubit_management} is
    // active (register grows dynamically on quantum.extract/qref.get), false if not.
    // nullopt means no quantum.device in this function.
    std::optional<bool> autoQubitManagement;

    // qubit-count state (cumulative counts, live / peak wires, wires at call sites)
    QubitUsage qubits;

    // merge another ResourceResult into this one. `composition` only affects how `qubits` is
    // merged: Sequential if `other` runs after what this already holds, Alternative if the two
    // are mutually exclusive paths.
    void mergeWith(const ResourceResult &other, MergeMethod method = MergeMethod::Sum,
                   Composition composition = Composition::Sequential);

    // multiply all counts by a scalar, which may be be fractional to account for probabilistic
    // counting sometimes employed in branches for example
    void multiplyBy(double scalar);

    // Serialize this function's resources into a JSON object.
    llvm::json::Object toJson() const;

    // It is used to store additional resource information
    // that is not covered by the core resource result
    llvm::SmallVector<std::unique_ptr<ResourceResultExtension>> extensions;

    ResourceResult() = default;
    ResourceResult(ResourceResult &&) = default;
    ResourceResult &operator=(ResourceResult &&) = default;
};

mlir::DictionaryAttr buildResourceDict(mlir::MLIRContext *ctx, const ResourceResult &result);

} // namespace catalyst
