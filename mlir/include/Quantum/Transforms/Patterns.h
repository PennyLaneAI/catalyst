// Copyright 2022-2025 Xanadu Quantum Technologies Inc.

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

#include <optional>

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/AllocatorBase.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

#include "Catalyst/Analysis/ResourceEffect.h"
#include "Quantum/Transforms/PassesEnums.h"

namespace catalyst {
namespace quantum {

/// Create or lookup a global string constant and return a pointer to it.
/// This is useful for creating string constants for QIR function calls.
mlir::Value getGlobalString(mlir::Location loc, mlir::OpBuilder &rewriter, mlir::StringRef key,
                            mlir::StringRef value, mlir::ModuleOp mod);

void populateResolveGateLevelAdjointPatterns(mlir::RewritePatternSet &);
void populateAdjointLoweringPatterns(mlir::RewritePatternSet &);
void populateCtrlLoweringPatterns(mlir::RewritePatternSet &);
void populateGridsynthPatterns(mlir::RewritePatternSet &patterns, double epsilon, bool pprBasis,
                               GridsynthMethod method);
/// What the gridsynth patterns replace an operation with, as the resource analysis estimates it.
std::optional<Substitution> getGridsynthSubstitution(OpSpecializationAttr specialization,
                                                     double epsilon, bool pprBasis,
                                                     GridsynthMethod method);
void populateQIRConversionPatterns(mlir::TypeConverter &, mlir::RewritePatternSet &, bool);
void populateCancelInversesPatterns(mlir::RewritePatternSet &);
void populateMergeRotationsPatterns(mlir::RewritePatternSet &);
void populateResolveStatePrepOperatorPatterns(mlir::RewritePatternSet &);
void populateIonsDecompositionPatterns(mlir::RewritePatternSet &);
void populateLoopBoundaryPatterns(mlir::RewritePatternSet &, unsigned int mode);

} // namespace quantum
} // namespace catalyst
