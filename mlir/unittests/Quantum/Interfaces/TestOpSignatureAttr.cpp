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

class OpSignatureAttrTest : public ::testing::Test {
  protected:
    OpSignatureAttrTest() { context.loadDialect<QuantumDialect>(); }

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

TEST_F(OpSignatureAttrTest, BuildFromParts) {
    NamedAttribute label(StringAttr::get(&context, "label"), StringAttr::get(&context, "hi"));
    auto signature = OpSignatureAttr::get(
        &context, "MyOp", {{"zeta", {f64()}}, {"alpha", {f64(), f64()}}},
        {{"x_wires", 2}, {"a_wires", 1}}, DictionaryAttr::get(&context, {label}), 42);

    // Parameters keep their operand order, wire arguments are kept in name order.
    DynamicShape expectedParams = {{"zeta", {f64()}}, {"alpha", {f64(), f64()}}};
    WireLens expectedWires = {{"a_wires", 1}, {"x_wires", 2}};
    EXPECT_EQ(signature.getDynamicShape(), expectedParams);
    EXPECT_EQ(signature.getWireLens(), expectedWires);
    EXPECT_EQ(signature.getNumBaseWires(), 3u);
    EXPECT_EQ(signature.getUid(), 42u);
    EXPECT_EQ(signature.getModifiers(), OpModifiers{});
    EXPECT_EQ(signature.getModifiedName(), "MyOp");

    // The graph op id sorts every group by name.
    EXPECT_EQ(signature.getGraphOpId(),
              "MyOp{alpha:[f64,f64],zeta:[f64]}{a_wires:1,x_wires:2}{label = \"hi\"}[42]");

    EXPECT_EQ(print(signature), "#quantum.op_signature<\"MyOp\", params = [zeta: f64, alpha: "
                                "(f64, f64)], wires = [a_wires: 1, x_wires: 2], static = {label "
                                "= \"hi\"}, uid = 42>");
}

TEST_F(OpSignatureAttrTest, WireOrderDoesNotMatter) {
    auto lhs = OpSignatureAttr::get(&context, "Op", {}, {{"b", 1}, {"a", 2}});
    auto rhs = OpSignatureAttr::get(&context, "Op", {}, {{"a", 2}, {"b", 1}});
    EXPECT_EQ(lhs, rhs);
}

TEST_F(OpSignatureAttrTest, ParameterOrderMatters) {
    auto lhs = OpSignatureAttr::get(&context, "Op", {{"a", {f64()}}, {"b", {f64()}}}, {});
    auto rhs = OpSignatureAttr::get(&context, "Op", {{"b", {f64()}}, {"a", {f64()}}}, {});
    EXPECT_NE(lhs, rhs);
    EXPECT_EQ(lhs.getGraphOpId(), rhs.getGraphOpId());
}

TEST_F(OpSignatureAttrTest, Modifiers) {
    auto base = OpSignatureAttr::get(&context, "RX", {{"0", {f64()}}}, {{"wires", 1}});
    OpModifiers modifiers{.adjoint = true, .numCtrls = 2, .numWorkWires = 1};
    auto modified = base.withModifiers(modifiers);

    EXPECT_NE(base, modified);
    EXPECT_EQ(modified.getBase(), base);
    EXPECT_EQ(modified.getModifiers(), modifiers);
    EXPECT_EQ(modified.getModifiedName(), "2C(Adjoint(RX))");

    // Work wires are spelled as a wire argument and a static argument in the graph op id.
    EXPECT_EQ(modified.getGraphOpId(), "2C(Adjoint(RX)){0:[f64]}{ctrl_work_wires:1,wires:1}"
                                       "{ctrl_work_wire_type = \"zeroed\"}");
    EXPECT_EQ(print(modified), "#quantum.op_signature<\"RX\", params = [0: f64], wires = [wires: "
                               "1], adjoint, ctrls = 2, zeroed_work_wires = 1>");

    // The type of the work wires only counts when there are work wires.
    EXPECT_EQ(base.withModifiers({.borrowedWorkWires = true}), base);
}

TEST_F(OpSignatureAttrTest, RoundTrip) {
    for (
        const char *text : {
            R"sig(#quantum.op_signature<"GlobalPhase", params = [phi: f64]>)sig",
            R"sig(#quantum.op_signature<"RX", params = [0: f64], wires = [wires: 1]>)sig",
            R"sig(#quantum.op_signature<"C(X)", params = ["the angle": tensor<2xf64>, x: ()]>)sig",
            R"sig(#quantum.op_signature<"PauliRot", params = [theta: f64], wires = [wires: 3], )sig"
            R"sig(static = {pauli_word = "XYZ"}>)sig",
            R"sig(#quantum.op_signature<"X", wires = [wires: 1], adjoint, ctrls = 3, )sig"
            R"sig(borrowed_work_wires = 2>)sig",
            R"sig(#quantum.op_signature<"Measure", wires = [a: 1, wires: ?]>)sig",
        }) {
        Attribute attr = parseAttribute(text, &context);
        ASSERT_TRUE(isa_and_nonnull<OpSignatureAttr>(attr)) << text;
        EXPECT_EQ(print(attr), text);
    }
}

TEST_F(OpSignatureAttrTest, DynamicNumberOfWires) {
    auto signature =
        OpSignatureAttr::get(&context, "Measure", {}, {{"wires", kDynamicNumWires}, {"a", 1}});
    WireLens expectedWires = {{"a", 1}, {"wires", kDynamicNumWires}};
    EXPECT_EQ(signature.getWireLens(), expectedWires);
    EXPECT_EQ(signature.getNumBaseWires(), kDynamicNumWires);
    EXPECT_EQ(signature.getGraphOpId(), "Measure{}{a:1,wires:?}{}");
}

TEST_F(OpSignatureAttrTest, ParseGraphOpId) {
    NamedAttribute label(StringAttr::get(&context, "label"), StringAttr::get(&context, "hi"));
    OpModifiers modifiers{.adjoint = true, .numCtrls = 2, .numWorkWires = 1};
    for (OpSignatureAttr signature : {
             OpSignatureAttr::get(&context, "RX", {{"0", {f64()}}}, {{"wires", 1}}),
             OpSignatureAttr::get(&context, "MyOp", {{"alpha", {f64(), f64()}}, {"zeta", {f64()}}},
                                  {{"a_wires", 1}, {"x_wires", 2}},
                                  DictionaryAttr::get(&context, {label}), 42),
             OpSignatureAttr::get(&context, "RX", {{"0", {f64()}}}, {{"wires", 1}}, {},
                                  std::nullopt, modifiers),
             OpSignatureAttr::get(&context, "Measure", {}, {{"wires", kDynamicNumWires}}),
         }) {
        EXPECT_EQ(OpSignatureAttr::parseGraphOpId(&context, signature.getGraphOpId()), signature)
            << signature.getGraphOpId();
    }

    // A gate name alone has no arguments.
    EXPECT_EQ(OpSignatureAttr::parseGraphOpId(&context, "Hadamard"),
              OpSignatureAttr::get(&context, "Hadamard", {}, {}));

    // The graph op id keeps no operand order, so the parameters come out in name order.
    auto reordered =
        OpSignatureAttr::get(&context, "MyOp", {{"zeta", {f64()}}, {"alpha", {f64()}}}, {});
    EXPECT_EQ(OpSignatureAttr::parseGraphOpId(&context, reordered.getGraphOpId()),
              OpSignatureAttr::get(&context, "MyOp", {{"alpha", {f64()}}, {"zeta", {f64()}}}, {}));
}

TEST_F(OpSignatureAttrTest, ParseMalformedGraphOpId) {
    // Silence the diagnostics of the expected failures.
    ScopedDiagnosticHandler handler(&context, [](Diagnostic &) { return success(); });
    for (const char *id : {
             "",
             "RX{0:f64}{wires:1}{}",
             "RX{0:[notatype]}{wires:1}{}",
             "RX{0:[f64,]}{wires:1}{}",
             "RX{0:[f64]}{wires:one}{}",
             "RX{0:[f64]}{wires:1}",
             "RX{0:[f64]}{wires:1}{}[x]",
             "RX{0:[f64]}{wires:1}{}junk",
         }) {
        EXPECT_FALSE(OpSignatureAttr::parseGraphOpId(&context, id)) << id;
    }
}

TEST_F(OpSignatureAttrTest, ParseInAnyFieldOrder) {
    Attribute attr =
        parseAttribute(R"sig(#quantum.op_signature<"Op", ctrls = 1, wires = [b: 1, a: )sig"
                       R"sig(2], adjoint, params = [p: i64]>)sig",
                       &context);
    EXPECT_EQ(print(attr),
              R"sig(#quantum.op_signature<"Op", params = [p: i64], wires = [a: 2, b: )sig"
              R"sig(1], adjoint, ctrls = 1>)sig");
}

TEST_F(OpSignatureAttrTest, ParseErrors) {
    // Silence the diagnostics of the expected failures.
    ScopedDiagnosticHandler handler(&context, [](Diagnostic &) { return success(); });
    for (const char *text : {
             R"sig(#quantum.op_signature<"Op", colour = 1>)sig",
             R"sig(#quantum.op_signature<"Op", ctrls = 1, ctrls = 2>)sig",
             R"sig(#quantum.op_signature<"Op", zeroed_work_wires = 1, borrowed_work_wires = 1>)sig",
             R"sig(#quantum.op_signature<"Op", wires = [a: 1, a: 2]>)sig",
             R"sig(#quantum.op_signature<"Op", params = [a: f64, a: f64]>)sig",
             R"sig(#quantum.op_signature<"Op", wires = [ctrl_work_wires: 1]>)sig",
             R"sig(#quantum.op_signature<"Op", static = {ctrl_work_wire_type = "zeroed"}>)sig",
             R"sig(#quantum.op_signature<"", wires = [a: 1]>)sig",
         }) {
        EXPECT_FALSE(parseAttribute(text, &context)) << text;
    }
}
