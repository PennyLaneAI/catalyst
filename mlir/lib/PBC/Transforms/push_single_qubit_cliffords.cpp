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

#define DEBUG_TYPE "push-single-qubit-cliffords"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "PBC/Transforms/Patterns.h"
#include "Quantum/IR/QuantumDialect.h"

using namespace llvm;
using namespace mlir;
using namespace catalyst;
using namespace catalyst::pbc;

namespace catalyst {
namespace pbc {

#define GEN_PASS_DECL_PUSHSINGLEQUBITCLIFFORDSPASS
#define GEN_PASS_DEF_PUSHSINGLEQUBITCLIFFORDSPASS
#include "PBC/Transforms/Passes.h.inc"

struct PushSingleQubitCliffordsPass
    : public impl::PushSingleQubitCliffordsPassBase<PushSingleQubitCliffordsPass> {
    using PushSingleQubitCliffordsPassBase::PushSingleQubitCliffordsPassBase;

    void runOnOperation() final {
        RewritePatternSet patterns(&getContext());
        populatePushSingleQubitCliffordsPatterns(patterns);

        // Pushing moves a Clifford strictly later on its qubit, fusing and absorbing remove
        // Cliffords, and pulling moves Cliffords out of a loop body, so the driver reaches a fixed
        // point without an iteration limit.
        GreedyRewriteConfig config;
        config.setMaxIterations(GreedyRewriteConfig::kNoLimit);
        // Top-down, an early Clifford fuses with later ones as it moves instead of each Clifford
        // travelling to the end on its own, which is quadratic in the circuit length.
        config.setUseTopDownTraversal(true);

        if (failed(applyPatternsGreedily(getOperation(), std::move(patterns), config))) {
            return signalPassFailure();
        }
    }
};

} // namespace pbc
} // namespace catalyst
