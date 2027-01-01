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

#include "Catalyst/Analysis/ResourceResult.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"

#include "Catalyst/Analysis/ResourceResultExtension.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/Support/JSON.h>

using namespace mlir;

using namespace llvm;

namespace catalyst {

using MergeMethod = ResourceResult::MergeMethod;

/// Helper: select merge function based on method enum.
template <typename T> static T applyMerge(T a, T b, MergeMethod method) {
    switch (method) {
    case MergeMethod::Max:
        return std::max(a, b);
    case MergeMethod::Min:
        return std::min(a, b);
    case MergeMethod::Sum:
        return a + b;
    }
    llvm_unreachable("unknown ResourceResult::MergeMethod");
}

// Merge a flat StringMap with a single operator[] per key.
template <typename Map> static void mergeStringMap(Map &dst, const Map &src, MergeMethod method) {
    for (const auto &entry : src) {
        auto &slot = dst[entry.getKey()];
        slot = applyMerge(slot, entry.getValue(), method);
    }
}

void ResourceResult::mergeWith(const ResourceResult &other, MergeMethod method) {
    for (const auto &opEntry : other.operations) {
        auto &innerDst = operations[opEntry.getKey()];
        for (const auto &sizeEntry : opEntry.getValue()) {
            auto &slot = innerDst[sizeEntry.first];
            slot = applyMerge(slot, sizeEntry.second, method);
        }
    }

    mergeStringMap(measurements, other.measurements, method);
    for (const auto &[specialization, count] : other.detailedOperations) {
        auto &slot = detailedOperations[specialization];
        slot = applyMerge(slot, count, method);
    }

    observedSpecializations.insert_range(other.observedSpecializations);
    for (const auto &[ctx, name] : other.modifierContexts) {
        modifierContexts.emplace(ctx, name);
    }

    mergeStringMap(classicalInstructions, other.classicalInstructions, method);
    mergeStringMap(functionCalls, other.functionCalls, method);
    for (const auto &entry : other.unexpandedFunctionCalls) {
        unexpandedFunctionCalls.insert(entry.getKey());
    }

    // varFunctionCalls hold identifiers for unknown dynamic counts. If the
    // same key appears twice, the merge result represents a new unknown value
    // such as Sum/Max/Min(lhs, rhs), not either input identifier.
    for (const auto &entry : other.varFunctionCalls) {
        auto [it, inserted] = varFunctionCalls.try_emplace(entry.getKey(), entry.getValue());
        if (!inserted) {
            it->second = static_cast<size_t>(hash_combine(
                entry.getKey(), it->second, entry.getValue(), static_cast<int>(method)));
        }
    }

    numAllocQubits = applyMerge(numAllocQubits, other.numAllocQubits, method);

    hasBranches = hasBranches || other.hasBranches;
    hasDynLoop = hasDynLoop || other.hasDynLoop;
    collectDetailedOperations = collectDetailedOperations || other.collectDetailedOperations;

    for (auto [ext, otherExt] : llvm::zip(extensions, other.extensions)) {
        assert(ext->name() == otherExt->name() && "extension names must match");
        ext->mergeWith(*otherExt, method);
    }
}

void ResourceResult::multiplyBy(double scalar) {
    for (auto &opEntry : operations) {
        for (auto &sizeEntry : opEntry.getValue()) {
            sizeEntry.second *= scalar;
        }
    }

    for (auto &entry : measurements) {
        entry.getValue() *= scalar;
    }

    for (auto &entry : detailedOperations) {
        entry.second *= scalar;
    }

    for (auto &entry : classicalInstructions) {
        entry.getValue() *= scalar;
    }

    for (auto &entry : functionCalls) {
        entry.getValue() *= scalar;
    }

    numAllocQubits *= scalar;

    for (auto &m : extensions) {
        m->multiplyBy(scalar);
    }
}

void ResourceResult::setOperationsFromSpecializations() {
    operations.clear();
    for (const auto &[specialization, count] : detailedOperations) {
        auto [name, size] = getOperationKey(specialization);
        operations[name][size] += count;
    }
}

std::pair<std::string, std::pair<int, int>>
getOperationKey(quantum::OpSpecializationAttr specialization) {
    size_t numBaseWires = specialization.getNumBaseWires();
    int numWires = numBaseWires == quantum::kDynamicNumWires
                       ? -1
                       : static_cast<int>(numBaseWires + specialization.getNumCtrls());
    int numParams = 0;
    for (const auto &[name, types] : specialization.getDynamicShape()) {
        numParams += types.size();
    }
    return {specialization.getModifiedName(), {numWires, numParams}};
}

// Emit a count as a JSON number. Counts are tracked as doubles to support probabilistic
// (fractional) count values. Integral counts are reported as integers; fractional counts are
// kept as is, since a caller may still multiply them (e.g. a hinted loop body), and rounding
// each body first would compound the error.
//
// JSON Schema (per function, keyed by name at the root):
//   metadata: { qnode, auto_qubit_management?, has_branches, device_name? }
//   num_qubits: { alloc, arg, total }
//   classical_instructions: { "dialect.op": count, ... }
//   quantum_operations: { "wires": { "op_name": count, ... }, ... }  // optional
//   function_calls: { static: { "fxn": count, ... }, dynamic: { "fxn": id, ... } }
//   measurement_processes: { "meas_type": count, ... }
//   extended_fields: { "<extension>": { "metric": value, ... }, ... }
//   (e.g. pbc_depth: { any_commuting_depth, qubit_disjoint_depth })
static llvm::json::Value countToJson(double count) {
    double rounded = std::round(count);
    if (std::abs(count - rounded) < 1e-9) {
        return llvm::json::Value(static_cast<int64_t>(rounded));
    }
    return llvm::json::Value(count);
}

llvm::json::Object ResourceResult::toJson() const {
    llvm::json::Object funcObj;

    /// Metadata
    llvm::json::Object metaDataObject;
    metaDataObject["device_name"] = deviceName;
    metaDataObject["qnode"] = isQnode;
    metaDataObject["has_branches"] = hasBranches;
    metaDataObject["auto_qubit_management"] = autoQubitManagement;
    funcObj["metadata"] = std::move(metaDataObject);

    /// Qubit Allocations
    llvm::json::Object numQubitObject;
    numQubitObject["alloc"] = countToJson(numAllocQubits);
    numQubitObject["arg"] = numArgQubits;
    numQubitObject["total"] = countToJson(numQubits());
    funcObj["num_qubits"] = std::move(numQubitObject);

    // Classical Operations
    llvm::json::Object classicalInstructionsObject;
    for (const auto &entry : classicalInstructions) {
        classicalInstructionsObject[entry.getKey()] = countToJson(entry.getValue());
    }
    funcObj["classical_instructions"] = std::move(classicalInstructionsObject);

    /// Quantum Operations
    llvm::DenseMap<int, llvm::DenseMap<StringRef, double>> quantumOperationCounts;
    for (const auto &opEntry : operations) {
        StringRef opName = opEntry.getKey();
        for (const auto &sizeEntry : opEntry.getValue()) {
            const auto &[nQubits, nParams] = sizeEntry.first;
            double count = sizeEntry.second;
            quantumOperationCounts[nQubits][opName] += count;
        }
    }
    llvm::json::Object quantumOperationObject;
    for (const auto &[nQubits, opCounts] : quantumOperationCounts) {
        auto [it, _] =
            quantumOperationObject.try_emplace(std::to_string(nQubits), llvm::json::Object{});
        for (const auto &[opName, count] : opCounts) {
            (*it->getSecond().getAsObject())[opName] = countToJson(count);
        }
    }
    funcObj["quantum_operations"] = std::move(quantumOperationObject);

    /// Function Calls
    llvm::json::Object functionObject;
    llvm::json::Object staticFunctionObject;
    for (const auto &entry : functionCalls) {
        staticFunctionObject[entry.getKey()] = llvm::json::Value(entry.getValue());
    }
    llvm::json::Object dynamicFunctionObject;
    for (const auto &entry : varFunctionCalls) {
        dynamicFunctionObject[entry.getKey()] = llvm::formatv("{0:x16}", entry.getValue()).str();
    }
    functionObject["static"] = std::move(staticFunctionObject);
    functionObject["dynamic"] = std::move(dynamicFunctionObject);
    funcObj["function_calls"] = std::move(functionObject);

    /// Measurement processes
    llvm::json::Object measurementObject;
    for (const auto &entry : measurements) {
        measurementObject[entry.getKey()] = countToJson(entry.getValue());
    }
    funcObj["measurement_processes"] = std::move(measurementObject);

    // Extension fields
    json::Object extendedFieldObject;
    for (const auto &ext : extensions) {
        auto json = ext->toJson();
        if (json != nullptr) {
            extendedFieldObject[ext->name()] = std::move(json);
        }
    }
    funcObj["extended_fields"] = std::move(extendedFieldObject);

    // Detail operations
    llvm::json::Object detailedOperationsObject;
    for (const auto &[specialization, count] : detailedOperations) {
        detailedOperationsObject[specialization.serialize()] = countToJson(count);
    }
    if (collectDetailedOperations) {
        funcObj["quantum_operations_detailed"] = std::move(detailedOperationsObject);
    }

    return funcObj;
}

/**
 * @brief Build a DictionaryAttr from a ResourceResult for annotating functions.
 *
 * The structure of the DictionaryAttr will mirror the JSON output,
 * but with MLIR attributes. Operations are listed as [specialization, count] pairs.
 *
 * Note that this is a simplified version of the ResourceResult
 * only including operations, measurements, and num_qubits,
 * but it can be extended to include more fields such as
 * classical instructions and function calls as needed
 * for the decomposition framework.
 *
 * @param ctx MLIRContext for creating attributes
 * @param result The ResourceResult to convert into attributes
 * @return DictionaryAttr representing the resource counts
 *
 */
DictionaryAttr buildResourceDict(MLIRContext *ctx, const ResourceResult &result) {

    assert(result.collectDetailedOperations && "detailedOperations should be collected");

    SmallVector<NamedAttribute> entries;
    // operations, in graph op id order
    SmallVector<std::pair<std::string, Attribute>> opsByGraphOpId;
    for (const auto &[specialization, count] : result.detailedOperations) {
        auto countAttr =
            IntegerAttr::get(IntegerType::get(ctx, 64), static_cast<int64_t>(std::llround(count)));
        opsByGraphOpId.emplace_back(specialization.serialize(),
                                    ArrayAttr::get(ctx, {specialization, countAttr}));
    }
    llvm::sort(opsByGraphOpId, llvm::less_first());
    SmallVector<Attribute> opsEntries;
    for (const auto &entry : opsByGraphOpId) {
        opsEntries.push_back(entry.second);
    }
    entries.push_back(
        NamedAttribute(StringAttr::get(ctx, "operations"), ArrayAttr::get(ctx, opsEntries)));

    // measurements
    SmallVector<NamedAttribute> measEntries;
    for (const auto &entry : result.measurements) {
        int64_t count = static_cast<int64_t>(std::llround(entry.getValue()));
        measEntries.push_back(NamedAttribute(StringAttr::get(ctx, entry.getKey()),
                                             IntegerAttr::get(IntegerType::get(ctx, 64), count)));
    }
    entries.push_back(NamedAttribute(StringAttr::get(ctx, "measurements"),
                                     DictionaryAttr::get(ctx, measEntries)));

    // scalars
    entries.push_back(
        NamedAttribute(StringAttr::get(ctx, "num_qubits"),
                       IntegerAttr::get(IntegerType::get(ctx, 64),
                                        static_cast<int64_t>(std::llround(result.numQubits())))));
    entries.push_back(
        NamedAttribute(StringAttr::get(ctx, "num_arg_qubits"),
                       IntegerAttr::get(IntegerType::get(ctx, 64), result.numArgQubits)));
    entries.push_back(NamedAttribute(
        StringAttr::get(ctx, "num_alloc_qubits"),
        IntegerAttr::get(IntegerType::get(ctx, 64),
                         static_cast<int64_t>(std::llround(result.numAllocQubits)))));

    return DictionaryAttr::get(ctx, entries);
}

} // namespace catalyst
