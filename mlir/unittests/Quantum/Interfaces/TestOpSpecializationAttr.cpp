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

#include <string>

#include "gtest/gtest.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"

#include "Quantum/IR/QuantumDialect.h"

using namespace mlir;
using namespace catalyst::quantum;

namespace {

class OpSpecializationAttrTest : public ::testing::Test {
  protected:
    OpSpecializationAttrTest() { context.loadDialect<QuantumDialect>(); }

    Type f64() { return Float64Type::get(&context); }

    std::string print(Attribute attr) {
        std::string out;
        llvm::raw_string_ostream os(out);
        attr.print(os);
        return out;
    }

    MLIRContext context;
};

} // namespace

TEST_F(OpSpecializationAttrTest, BuildFromParts) {
    NamedAttribute label(StringAttr::get(&context, "label"), StringAttr::get(&context, "hi"));
    auto specialization = OpSpecializationAttr::get(
        &context, "MyOp", {{"zeta", {f64()}}, {"alpha", {f64(), f64()}}},
        {{"x_wires", 2}, {"a_wires", 1}}, DictionaryAttr::get(&context, {label}), 42);

    // Parameters keep their operand order, wire arguments are kept in name order.
    DynamicShape expectedParams = {{"zeta", {f64()}}, {"alpha", {f64(), f64()}}};
    WireLens expectedWires = {{"a_wires", 1}, {"x_wires", 2}};
    EXPECT_EQ(specialization.getDynamicShape(), expectedParams);
    EXPECT_EQ(specialization.getWireLens(), expectedWires);
    EXPECT_EQ(specialization.getNumBaseWires(), 3u);
    EXPECT_EQ(specialization.getUid(), 42u);
    EXPECT_EQ(specialization.getModifiers(), OpModifiers{});
    EXPECT_EQ(specialization.getModifiedName(), "MyOp");

    // The graph op id sorts every group by name.
    EXPECT_EQ(specialization.serialize(),
              "MyOp{alpha:[f64,f64],zeta:[f64]}{a_wires:1,x_wires:2}{label = \"hi\"}[42]");

    EXPECT_EQ(print(specialization),
              "#quantum.op_specialization<\"MyOp\", params = [zeta: f64, alpha: "
              "(f64, f64)], wires = [a_wires: 1, x_wires: 2], static = {label "
              "= \"hi\"}, uid = 42>");
}

TEST_F(OpSpecializationAttrTest, WireOrderDoesNotMatter) {
    auto lhs = OpSpecializationAttr::get(&context, "Op", {}, {{"b", 1}, {"a", 2}});
    auto rhs = OpSpecializationAttr::get(&context, "Op", {}, {{"a", 2}, {"b", 1}});
    EXPECT_EQ(lhs, rhs);
}

TEST_F(OpSpecializationAttrTest, ParameterOrderMatters) {
    auto lhs = OpSpecializationAttr::get(&context, "Op", {{"a", {f64()}}, {"b", {f64()}}}, {});
    auto rhs = OpSpecializationAttr::get(&context, "Op", {{"b", {f64()}}, {"a", {f64()}}}, {});
    EXPECT_NE(lhs, rhs);
    EXPECT_EQ(lhs.serialize(), rhs.serialize());
}

TEST_F(OpSpecializationAttrTest, Modifiers) {
    auto base = OpSpecializationAttr::get(&context, "RX", {{"0", {f64()}}}, {{"wires", 1}});
    OpModifiers modifiers{.adjoint = true, .numCtrls = 2, .numWorkWires = 1};
    auto modified = base.withModifiers(modifiers);

    EXPECT_NE(base, modified);
    EXPECT_EQ(modified.getBase(), base);
    EXPECT_EQ(modified.getModifiers(), modifiers);
    EXPECT_EQ(modified.getModifiedName(), "2C(Adjoint(RX))");

    // Work wires are spelled as a wire argument and a static argument in the graph op id.
    EXPECT_EQ(modified.serialize(), "2C(Adjoint(RX)){0:[f64]}{ctrl_work_wires:1,wires:1}"
                                    "{ctrl_work_wire_type = \"zeroed\"}");
    EXPECT_EQ(print(modified),
              "#quantum.op_specialization<\"RX\", params = [0: f64], wires = [wires: "
              "1], adjoint, ctrls = 2, zeroed_work_wires = 1>");

    // The type of the work wires only counts when there are work wires.
    EXPECT_EQ(base.withModifiers({.borrowedWorkWires = true}), base);
}

TEST_F(OpSpecializationAttrTest, RoundTrip) {
    for (
        const char *text : {
            R"spec(#quantum.op_specialization<"GlobalPhase", params = [phi: f64]>)spec",
            R"spec(#quantum.op_specialization<"RX", params = [0: f64], wires = [wires: 1]>)spec",
            R"spec(#quantum.op_specialization<"C(X)", params = ["the angle": tensor<2xf64>, x: ()]>)spec",
            R"spec(#quantum.op_specialization<"PauliRot", params = [theta: f64], wires = [wires: 3], )spec"
            R"spec(static = {pauli_word = "XYZ"}>)spec",
            R"spec(#quantum.op_specialization<"X", wires = [wires: 1], adjoint, ctrls = 3, )spec"
            R"spec(borrowed_work_wires = 2>)spec",
            R"spec(#quantum.op_specialization<"Measure", wires = [a: 1, wires: ?]>)spec",
        }) {
        Attribute attr = parseAttribute(text, &context);
        ASSERT_TRUE(isa_and_nonnull<OpSpecializationAttr>(attr)) << text;
        EXPECT_EQ(print(attr), text);
    }
}

TEST_F(OpSpecializationAttrTest, DynamicNumberOfWires) {
    auto specialization =
        OpSpecializationAttr::get(&context, "Measure", {}, {{"wires", kDynamicNumWires}, {"a", 1}});
    WireLens expectedWires = {{"a", 1}, {"wires", kDynamicNumWires}};
    EXPECT_EQ(specialization.getWireLens(), expectedWires);
    EXPECT_EQ(specialization.getNumBaseWires(), kDynamicNumWires);
    EXPECT_EQ(specialization.serialize(), "Measure{}{a:1,wires:?}{}");
}

TEST_F(OpSpecializationAttrTest, ParseInAnyFieldOrder) {
    Attribute attr =
        parseAttribute(R"spec(#quantum.op_specialization<"Op", ctrls = 1, wires = [b: 1, a: )spec"
                       R"spec(2], adjoint, params = [p: i64]>)spec",
                       &context);
    EXPECT_EQ(print(attr),
              R"spec(#quantum.op_specialization<"Op", params = [p: i64], wires = [a: 2, b: )spec"
              R"spec(1], adjoint, ctrls = 1>)spec");
}

TEST_F(OpSpecializationAttrTest, ParseErrors) {
    // Silence the diagnostics of the expected failures.
    ScopedDiagnosticHandler handler(&context, [](Diagnostic &) { return success(); });
    for (
        const char *text : {
            R"spec(#quantum.op_specialization<"Op", colour = 1>)spec",
            R"spec(#quantum.op_specialization<"Op", ctrls = 1, ctrls = 2>)spec",
            R"spec(#quantum.op_specialization<"Op", zeroed_work_wires = 1, borrowed_work_wires = 1>)spec",
            R"spec(#quantum.op_specialization<"Op", wires = [a: 1, a: 2]>)spec",
            R"spec(#quantum.op_specialization<"Op", params = [a: f64, a: f64]>)spec",
            R"spec(#quantum.op_specialization<"Op", wires = [ctrl_work_wires: 1]>)spec",
            R"spec(#quantum.op_specialization<"Op", static = {ctrl_work_wire_type = "zeroed"}>)spec",
            R"spec(#quantum.op_specialization<"", wires = [a: 1]>)spec",
        }) {
        EXPECT_FALSE(parseAttribute(text, &context)) << text;
    }
}
