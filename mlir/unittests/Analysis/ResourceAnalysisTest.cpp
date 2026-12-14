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

#include "Catalyst/Analysis/ResourceAnalysis.h"

#include <memory>

#include "gtest/gtest.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/TypeID.h"

#include "Quantum/IR/QuantumDialect.h"

using namespace mlir;
using namespace catalyst;

namespace {
struct SharedAnalysis {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SharedAnalysis)

    explicit SharedAnalysis(Operation *) {}
    int initializedExtensions = 0;
};

struct TestResult : ResourceResultExtension {
    llvm::StringRef name() const override { return "test"; }
    llvm::json::Value toJson() const override { return nullptr; }
};

struct TestExtension : ResourceAnalysisExtensionOf<TestResult> {
    explicit TestExtension(llvm::SmallVector<int> &observations) : observations(observations) {}

    llvm::StringRef name() const override { return "test"; }

    void initialize(AnalysisManager analysisManager) override {
        sharedAnalysis = &analysisManager.getAnalysis<SharedAnalysis>();
        sharedAnalysis->initializedExtensions = 10;
    }

    void analyze(Region &, TestResult &, bool) override {
        observations.push_back(sharedAnalysis ? sharedAnalysis->initializedExtensions : 0);
    }

    llvm::SmallVector<int> &observations;
    SharedAnalysis *sharedAnalysis = nullptr;
};

TEST(ResourceAnalysis, ExtensionsShareAnalysisBeforeTraversal) {
    MLIRContext context;
    context.loadDialect<func::FuncDialect>();
    auto module = parseSourceString<ModuleOp>("func.func @test() { return }", &context);
    ASSERT_TRUE(module);

    llvm::SmallVector<int> observations;
    auto provider = [&] { return std::make_unique<TestExtension>(observations); };
    ResourceAnalysis analysis(*module, {provider});

    EXPECT_EQ(observations, (llvm::SmallVector<int>{10}));
}

// Self-recursive and mutually-recursive SCCs each emit one incomplete-flatten warning.
TEST(ResourceAnalysis, RecursionEmitsSelfAndMutualWarnings) {
    MLIRContext context;
    context.loadDialect<func::FuncDialect>();
    auto module = parseSourceString<ModuleOp>(R"mlir(
        func.func @entry() attributes {llvm.emit_c_interface} {
            func.call @self_rec() : () -> ()
            func.call @first() : () -> ()
            return
        }
        func.func private @self_rec() {
            func.call @self_rec() : () -> ()
            return
        }
        func.func private @first() {
            func.call @second() : () -> ()
            return
        }
        func.func private @second() {
            func.call @first() : () -> ()
            return
        }
    )mlir",
                                              &context);
    ASSERT_TRUE(module);

    unsigned warnings = 0;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
        EXPECT_EQ(diagnostic.getSeverity(), DiagnosticSeverity::Warning);
        EXPECT_NE(diagnostic.str().find("Recursive calls are not flattened"), std::string::npos);
        ++warnings;
        return success();
    });

    ResourceAnalysis analysis(*module);
    EXPECT_EQ(warnings, 2u);
}

// getFlattenedResource folds reachable static callees into gate totals.
TEST(ResourceAnalysis, GetFlattenedResourceTotals) {
    MLIRContext context;
    context.loadDialect<arith::ArithDialect, func::FuncDialect, quantum::QuantumDialect>();
    auto module = parseSourceString<ModuleOp>(R"mlir(
        func.func @entry(%q: !quantum.bit, %c: !quantum.bit) -> !quantum.bit
            attributes {llvm.emit_c_interface} {
            %true = arith.constant true
            %oc, %oq = quantum.ctrl(%c) ctrlvals(%true) (%q)
                : !quantum.bit -> !quantum.bit {
            ^bb0(%a: !quantum.bit):
                %m = func.call @mid(%a) : (!quantum.bit) -> !quantum.bit
                %n = func.call @mid(%m) : (!quantum.bit) -> !quantum.bit
                quantum.yield %n : !quantum.bit
            }
            return %oq : !quantum.bit
        }
        func.func private @mid(%q: !quantum.bit) -> !quantum.bit {
            %x = quantum.custom "PauliX"() %q : !quantum.bit
            %out = func.call @helper(%x) : (!quantum.bit) -> !quantum.bit
            return %out : !quantum.bit
        }
        func.func private @helper(%q: !quantum.bit) -> !quantum.bit {
            %out = quantum.custom "Hadamard"() %q : !quantum.bit
            return %out : !quantum.bit
        }
    )mlir",
                                              &context);
    ASSERT_TRUE(module);

    ResourceAnalysis analysis(*module);

    const auto *flat = analysis.getFlattenedResource("entry");
    ASSERT_NE(flat, nullptr);
    // 2 calls to @mid under ctrl × (1 PauliX + 1 Hadamard via @helper)
    EXPECT_EQ(flat->operations.lookup("1C(PauliX)").lookup({2, 0}), 2);
    EXPECT_EQ(flat->operations.lookup("1C(Hadamard)").lookup({2, 0}), 2);
    EXPECT_EQ(flat->functionCalls.lookup("1C_mid"), 2);
    EXPECT_EQ(flat->functionCalls.lookup("1C_helper"), 2);
}

// FuncOp ctor analyzes a single function without a module entry walk.
TEST(ResourceAnalysis, FuncOpCtor) {
    MLIRContext context;
    context.loadDialect<func::FuncDialect, quantum::QuantumDialect>();
    auto module = parseSourceString<ModuleOp>(R"mlir(
        func.func @only(%q: !quantum.bit) -> !quantum.bit {
            %out = quantum.custom "PauliX"() %q : !quantum.bit
            return %out : !quantum.bit
        }
    )mlir",
                                              &context);
    ASSERT_TRUE(module);
    auto function = module->lookupSymbol<func::FuncOp>("only");

    ResourceAnalysis analysis(function);
    EXPECT_EQ(analysis.getEntryFunc(), "only");
    EXPECT_EQ(analysis.getResults().size(), 1u);

    const auto *result = analysis.getResult("only");
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->operations.lookup("PauliX").lookup({1, 0}), 1);
}
} // namespace
