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

#include "Catalyst/Analysis/ResourceEffect.h"

#include <optional>

#include "gtest/gtest.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/Pass.h"

#include "Quantum/IR/QuantumDialect.h"

using namespace mlir;
using namespace catalyst;
using catalyst::quantum::OpSpecializationAttr;

namespace {

struct TestPass : public PassWrapper<TestPass, OperationPass<>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestPass)

    void runOnOperation() override {}

    int multiplicity = 2;
};

class ResourceEffectTest : public ::testing::Test {
  protected:
    ResourceEffectTest() { context.loadDialect<quantum::QuantumDialect>(); }

    /// The specialization of an operator `name` on `numWires` wires, with one f64 param if `param`.
    OpSpecializationAttr getSpecialization(StringRef name, size_t numWires, bool param = false,
                                           quantum::OpModifiers modifiers = {}) {
        quantum::DynamicShape params;
        if (param) {
            params.push_back({"0", {Float64Type::get(&context)}});
        }
        return OpSpecializationAttr::get(&context, name, params, {{"wires", numWires}}, {},
                                         std::nullopt, modifiers);
    }

    OpSpecializationAttr a() { return getSpecialization("A", 1); }
    OpSpecializationAttr b() { return getSpecialization("B", 1, /*param=*/true); }
    OpSpecializationAttr c() { return getSpecialization("C", 2); }
    OpSpecializationAttr m() { return getSpecialization("M", 1); }

    /// 3 A and 1 C, which are decomposable ops, and 2 M, which is not, on 5 qubits.
    ResourceResult makeFunction() {
        ResourceResult function;
        function.detailedOperations[a()] = 3;
        function.detailedOperations[c()] = 1;
        function.detailedOperations[m()] = 2;
        function.observedSpecializations.insert(a());
        function.observedSpecializations.insert(c());
        function.numAllocQubits = 5;
        function.setOperationsFromSpecializations();
        return function;
    }

    /// A -> B x multiplicity on one new qubit; everything else is kept.
    SubstitutionRule replaceA() {
        return [this](OpSpecializationAttr specialization,
                      const Pass &pass) -> std::optional<Substitution> {
            if (specialization != a()) {
                return std::nullopt;
            }
            int multiplicity = static_cast<const TestPass &>(pass).multiplicity;
            return Substitution{{{b(), static_cast<double>(multiplicity), /*decomposable=*/true}},
                                /*numAllocQubits=*/1};
        };
    }

    MLIRContext context;
};

TEST_F(ResourceEffectTest, SubstitutionReplacesMatchingOperations) {
    TestPass pass;
    ResourceResult function = makeFunction();
    makeSubstitutionEffect(replaceA())->apply(function, pass);

    EXPECT_FALSE(function.detailedOperations.contains(a()));
    EXPECT_FALSE(function.observedSpecializations.contains(a()));
    EXPECT_EQ(function.detailedOperations.lookup(b()), 6);
    EXPECT_TRUE(function.observedSpecializations.contains(b()));
    EXPECT_EQ(function.detailedOperations.lookup(c()), 1);
    EXPECT_TRUE(function.observedSpecializations.contains(c()));
    EXPECT_EQ(function.detailedOperations.lookup(m()), 2);
    EXPECT_FALSE(function.observedSpecializations.contains(m()));
    EXPECT_EQ(function.numAllocQubits, 8);

    // The counts by name follow the specializations
    EXPECT_FALSE(function.operations.contains("A"));
    EXPECT_EQ((function.operations["B"][{1, 1}]), 6);
    EXPECT_EQ((function.operations["C"][{2, 0}]), 1);
    EXPECT_EQ((function.operations["M"][{1, 0}]), 2);
}

TEST_F(ResourceEffectTest, SubstitutionMergesWithExistingOperations) {
    TestPass pass;
    ResourceResult function = makeFunction();
    function.detailedOperations[b()] = 4;
    makeSubstitutionEffect(replaceA())->apply(function, pass);

    EXPECT_EQ(function.detailedOperations.lookup(b()), 10);
    EXPECT_EQ((function.operations["B"][{1, 1}]), 10);
}

TEST_F(ResourceEffectTest, SubstitutionCanRemoveOperations) {
    TestPass pass;
    ResourceResult function = makeFunction();
    auto removeC = [&](OpSpecializationAttr specialization,
                       const Pass &) -> std::optional<Substitution> {
        return specialization == c() ? std::optional<Substitution>(Substitution{}) : std::nullopt;
    };
    makeSubstitutionEffect(removeC)->apply(function, pass);

    EXPECT_FALSE(function.detailedOperations.contains(c()));
    EXPECT_FALSE(function.observedSpecializations.contains(c()));
    EXPECT_FALSE(function.operations.contains("C"));
    EXPECT_EQ(function.detailedOperations.lookup(a()), 3);
    EXPECT_EQ(function.numAllocQubits, 5);
}

TEST_F(ResourceEffectTest, SubstitutionKeepsItsOwnReplacement) {
    TestPass pass;
    ResourceResult function = makeFunction();
    auto addB = [&](OpSpecializationAttr specialization,
                    const Pass &) -> std::optional<Substitution> {
        if (specialization != a()) {
            return std::nullopt;
        }
        return Substitution{{{a(), 1, /*decomposable=*/true}, {b(), 1, /*decomposable=*/false}}};
    };
    makeSubstitutionEffect(addB)->apply(function, pass);

    EXPECT_EQ(function.detailedOperations.lookup(a()), 3);
    EXPECT_TRUE(function.observedSpecializations.contains(a()));
    // B is not a decomposable op, so a later decomposition keeps it
    EXPECT_EQ(function.detailedOperations.lookup(b()), 3);
    EXPECT_FALSE(function.observedSpecializations.contains(b()));
}

TEST_F(ResourceEffectTest, IdentityKeepsResources) {
    TestPass pass;
    ResourceResult function = makeFunction();
    makeIdentityEffect()->apply(function, pass);

    EXPECT_EQ(function.detailedOperations.lookup(a()), 3);
    EXPECT_EQ(function.detailedOperations.lookup(c()), 1);
    EXPECT_EQ((function.operations["A"][{1, 0}]), 3);
    EXPECT_EQ(function.numAllocQubits, 5);
}

TEST_F(ResourceEffectTest, TransferUpdatesFunction) {
    TestPass pass;
    ResourceResult function = makeFunction();
    auto merge = [&](ResourceResult &resources, const Pass &) {
        resources.detailedOperations[a()] = 1;
        resources.detailedOperations[c()] = 0;
        resources.detailedOperations[b()] = 1;
        resources.observedSpecializations.insert(b());
    };
    makeTransferEffect(merge)->apply(function, pass);

    EXPECT_EQ(function.detailedOperations.lookup(a()), 1);
    EXPECT_FALSE(function.detailedOperations.contains(c()));
    EXPECT_FALSE(function.observedSpecializations.contains(c()));
    EXPECT_TRUE(function.observedSpecializations.contains(b()));
    EXPECT_EQ((function.operations["A"][{1, 0}]), 1);
    EXPECT_FALSE(function.operations.contains("C"));
    EXPECT_EQ((function.operations["B"][{1, 1}]), 1);
}

TEST_F(ResourceEffectTest, OperationKeyCountsControlsAndParams) {
    quantum::OpModifiers modifiers;
    modifiers.adjoint = true;
    modifiers.numCtrls = 2;
    modifiers.numWorkWires = 1;
    auto [name, size] = getOperationKey(getSpecialization("RX", 1, /*param=*/true, modifiers));
    EXPECT_EQ(name, "2C(Adjoint(RX))");
    EXPECT_EQ(size, (std::pair<int, int>{3, 1}));

    auto [dynamicName, dynamicSize] =
        getOperationKey(getSpecialization("MultiRZ", quantum::kDynamicNumWires, /*param=*/true));
    EXPECT_EQ(dynamicName, "MultiRZ");
    EXPECT_EQ(dynamicSize, (std::pair<int, int>{-1, 1}));
}

TEST_F(ResourceEffectTest, VerifyUsesOptionsVerifier) {
    TestPass pass;
    Location loc = UnknownLoc::get(&context);
    EXPECT_TRUE(succeeded(makeIdentityEffect()->verify(pass, loc)));

    auto rejectAll = [](const Pass &, Location) { return failure(); };
    EXPECT_TRUE(failed(makeSubstitutionEffect(replaceA(), rejectAll)->verify(pass, loc)));
    EXPECT_TRUE(failed(
        makeTransferEffect([](ResourceResult &, const Pass &) {}, rejectAll)->verify(pass, loc)));
}

TEST(ResourceEffectRegistry, LookupByPassArgument) {
    ResourceEffectRegistry &registry = ResourceEffectRegistry::get();
    EXPECT_EQ(registry.lookup("test-unregistered-pass"), nullptr);

    auto effect = makeIdentityEffect();
    const ResourceEffect *registered = effect.get();
    registry.add("test-registered-pass", std::move(effect));
    EXPECT_EQ(registry.lookup("test-registered-pass"), registered);

    registry.add("test-registered-pass", makeIdentityEffect());
    EXPECT_EQ(registry.lookup("test-registered-pass"), registered);
}

} // namespace
