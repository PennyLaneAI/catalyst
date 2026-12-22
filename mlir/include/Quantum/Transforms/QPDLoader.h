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

#include <cstdint>
#include <string>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinAttributes.h"

#include "Quantum/IR/QuantumAttrDefs.h"

namespace catalyst::quantum {

/// A decomposition rule the compiler already has. The frontend doesn't trace a rule again when it
/// has the same target, frontend name and resources.
struct AvailableRule {
    OpSpecializationAttr target;
    mlir::StringAttr frontendName;
    llvm::SmallVector<std::pair<OpSpecializationAttr, int64_t>> resources;
};

// Keep Python exceptions inside the plugin: compiler passes are built without exception support.
using PythonRuleLoweringFn = bool (*)(llvm::ArrayRef<OpSpecializationAttr> requested,
                                      llvm::ArrayRef<AvailableRule> availableRules,
                                      std::string &mlirText, std::string &errorMessage);

extern PythonRuleLoweringFn pythonRuleLowering;

bool loadQPD(std::string libQPDPath, std::string libpythonPath);

} // namespace catalyst::quantum
