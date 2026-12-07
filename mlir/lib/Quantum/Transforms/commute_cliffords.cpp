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

#define DEBUG_TYPE "commute-cliffords"

#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "Quantum/IR/QuantumOps.h"
#include "Quantum/Transforms/Patterns.h"

using namespace llvm;
using namespace mlir;
using namespace catalyst::quantum;

namespace catalyst {
namespace quantum {

#define GEN_PASS_DEF_COMMUTECLIFFORDSPASS
#include "Quantum/Transforms/Passes.h.inc"

struct CommuteCliffordsPass : impl::CommuteCliffordsPassBase<CommuteCliffordsPass> {
    using CommuteCliffordsPassBase::CommuteCliffordsPassBase;

    void runOnOperation() final {
        LLVM_DEBUG(dbgs() << "commute cliffords pass\n");

        RewritePatternSet patterns(&getContext());
        populateCommuteCliffordsPatterns(patterns);

        // Every rewrite moves a single-qubit Clifford strictly later on its wire, so the driver
        // reaches a fixed point without an iteration limit.
        GreedyRewriteConfig config;
        config.setMaxIterations(GreedyRewriteConfig::kNoLimit);

        if (failed(applyPatternsGreedily(getOperation(), std::move(patterns), config))) {
            return signalPassFailure();
        }
    }
};

} // namespace quantum
} // namespace catalyst
