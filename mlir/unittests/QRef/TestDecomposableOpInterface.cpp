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

#include <array>
#include <cstddef>
#include <string>

#include "gtest/gtest.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Format.h" // for gtest printing on failure
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/Parser/Parser.h"

#include "QRef/IR/QRefDialect.h"
#include "QRef/IR/QRefInterfaces.h"
#include "QRef/IR/QRefOps.h"

using namespace mlir;
using namespace catalyst::qref;

/// The upstream MLIR Test dialect does not have a header we can include
/// We must declare the registration function, and link to the corresponding upstream target
/// in CMake.
namespace test {
void registerTestDialect(mlir::DialectRegistry &);
} // namespace test

TEST(DecomposableOpInterfaceTests, CustomOp) {
    std::string moduleStr = R"mlir(
module {
    %angle = arith.constant 3.1 : f64
    %q0 = qref.alloc_qb : !qref.bit
    %q1 = qref.alloc_qb : !qref.bit
    qref.custom "RX"(%angle) %q0, %q1 : !qref.bit, !qref.bit
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp customOp = *module->getOps<CustomOp>().begin();

    ASSERT_EQ(customOp.getOperatorName(), "RX");
    ASSERT_TRUE(customOp.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {{"0", {Float64Type::get(&context)}}};
    ASSERT_EQ(customOp.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"wires", 2}};
    ASSERT_EQ(customOp.getWireLens(), expectedWires);

    ASSERT_EQ(customOp.getStaticData().size(), 0);

    ASSERT_EQ(customOp.getSpecialization().serialize(), "RX{0:[f64]}{wires:2}{}");
}

TEST(DecomposableOpInterfaceTests, MultiControlledCustomOp) {
    std::string moduleStr = R"mlir(
module {
  %true = arith.constant true
  %q0 = qref.alloc_qb : !qref.bit
  %c0 = qref.alloc_qb : !qref.bit
  %c1 = qref.alloc_qb : !qref.bit
  qref.custom "PauliX"() %q0 ctrls(%c0, %c1) ctrlvals(%true, %true) : !qref.bit ctrls !qref.bit, !qref.bit
}
    )mlir";

    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp op = *module->getOps<CustomOp>().begin();

    ASSERT_TRUE(op.isModifiable());
    // Two control wires fold as `2C(...)`
    ASSERT_EQ(op.getSpecialization().serialize(), "2C(PauliX){}{wires:1}{}");
}

TEST(DecomposableOpInterfaceTests, ControlledAdjointCustomOp) {
    std::string moduleStr = R"mlir(
module {
  %true = arith.constant true
  %angle = arith.constant 0.1 : f64
  %q0 = qref.alloc_qb : !qref.bit
  %c0 = qref.alloc_qb : !qref.bit
  qref.custom "RX"(%angle) %q0 adj ctrls(%c0) ctrlvals(%true) : !qref.bit ctrls !qref.bit
}
    )mlir";

    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp op = *module->getOps<CustomOp>().begin();

    ASSERT_TRUE(op.isModifiable());
    // Modifiers fold control-outermost
    ASSERT_EQ(op.getSpecialization().serialize(), "1C(Adjoint(RX)){0:[f64]}{wires:1}{}");
}

TEST(DecomposableOpInterfaceTests, MultiControlledAdjointCustomOp) {
    std::string moduleStr = R"mlir(
module {
  %true = arith.constant true
  %angle = arith.constant 0.1 : f64
  %q0 = qref.alloc_qb : !qref.bit
  %c0 = qref.alloc_qb : !qref.bit
  %c1 = qref.alloc_qb : !qref.bit
  qref.custom "RX"(%angle) %q0 adj ctrls(%c0, %c1) ctrlvals(%true, %true) : !qref.bit ctrls !qref.bit, !qref.bit
}
    )mlir";

    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp op = *module->getOps<CustomOp>().begin();

    ASSERT_TRUE(op.isModifiable());
    // Controls + Adjoint folding
    ASSERT_EQ(op.getSpecialization().serialize(), "2C(Adjoint(RX)){0:[f64]}{wires:1}{}");
}

TEST(DecomposableOpInterfaceTests, MultiRZOp) {
    std::string moduleStr = R"mlir(
module {
  %angle = arith.constant 3.1 : f64
  %q0 = qref.alloc_qb : !qref.bit
  %q1 = qref.alloc_qb : !qref.bit
  %q2 = qref.alloc_qb : !qref.bit
  qref.multirz(%angle) %q0, %q1, %q2 : !qref.bit, !qref.bit, !qref.bit
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp multiRZ = *module->getOps<MultiRZOp>().begin();

    ASSERT_EQ(multiRZ.getOperatorName(), "MultiRZ");
    ASSERT_TRUE(multiRZ.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {{"theta", {Float64Type::get(&context)}}};
    ASSERT_EQ(multiRZ.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"wires", 3}};
    ASSERT_EQ(multiRZ.getWireLens(), expectedWires);

    ASSERT_EQ(multiRZ.getStaticData().size(), 0);

    ASSERT_EQ(multiRZ.getSpecialization().serialize(), "MultiRZ{theta:[f64]}{wires:3}{}");
}

TEST(DecomposableOpInterfaceTests, PauliRotOp) {
    std::string moduleStr = R"mlir(
module {
  %angle = arith.constant 3.1 : f64
  %q0 = qref.alloc_qb : !qref.bit
  %q1 = qref.alloc_qb : !qref.bit
  %q2 = qref.alloc_qb : !qref.bit
  qref.paulirot ["X", "Y", "Z"] (%angle) %q0, %q1, %q2 : !qref.bit, !qref.bit, !qref.bit
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp paulirot = *module->getOps<PauliRotOp>().begin();

    ASSERT_EQ(paulirot.getOperatorName(), "PauliRot");
    ASSERT_TRUE(paulirot.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {{"theta", {Float64Type::get(&context)}}};
    ASSERT_EQ(paulirot.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"wires", 3}};
    ASSERT_EQ(paulirot.getWireLens(), expectedWires);

    mlir::NamedAttribute entry(mlir::StringAttr::get(&context, "pauli_word"),
                               mlir::StringAttr::get(&context, "XYZ"));
    mlir::DictionaryAttr expectedStaticData = mlir::DictionaryAttr::get(&context, {entry});
    ASSERT_EQ(paulirot.getStaticData(), expectedStaticData);

    ASSERT_EQ(paulirot.getSpecialization().serialize(),
              "PauliRot{theta:[f64]}{wires:3}{pauli_word = \"XYZ\"}");
}

TEST(DecomposableOpInterfaceTests, PCPhaseOP) {
    std::string moduleStr = R"mlir(
module {
  %theta = arith.constant 3.7 : f64
  %q0 = qref.alloc_qb : !qref.bit
  %q1 = qref.alloc_qb : !qref.bit
  %q2 = qref.alloc_qb : !qref.bit
  qref.pcphase(%theta, dim : 0) %q0, %q1 ctrls(%q2) : !qref.bit, !qref.bit ctrls !qref.bit
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp pcphase = *module->getOps<PCPhaseOp>().begin();

    ASSERT_EQ(pcphase.getOperatorName(), "PCPhase");
    ASSERT_TRUE(pcphase.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {{"phi", {Float64Type::get(&context)}}};
    ASSERT_EQ(pcphase.getDynamicShape(), expectedDynamicShape);

    // Controls are not part of the gate wires considered by the decomp interface
    catalyst::qref::WireLens expectedWires = {{"wires", 2}};
    ASSERT_EQ(pcphase.getWireLens(), expectedWires);

    mlir::NamedAttribute entry(mlir::StringAttr::get(&context, "dim"),
                               mlir::IntegerAttr::get(mlir::IntegerType::get(&context, 64), 0));
    mlir::DictionaryAttr expectedStaticData = mlir::DictionaryAttr::get(&context, {entry});
    ASSERT_EQ(pcphase.getStaticData(), expectedStaticData);

    ASSERT_EQ(pcphase.getSpecialization().serialize(),
              "1C(PCPhase){phi:[f64]}{wires:2}{dim = 0 : i64}");
}

TEST(DecomposableOpInterfaceTests, GlobalPhaseOp) {
    std::string moduleStr = R"mlir(
module {
  %angle = arith.constant 3.1 : f64
  qref.gphase(%angle)
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp gphase = *module->getOps<GlobalPhaseOp>().begin();

    ASSERT_EQ(gphase.getOperatorName(), "GlobalPhase");
    ASSERT_TRUE(gphase.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {
        {"phi", {mlir::Float64Type::get(&context)}}};
    ASSERT_EQ(gphase.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {};
    ASSERT_EQ(gphase.getWireLens(), expectedWires);

    ASSERT_EQ(gphase.getStaticData().size(), 0);

    ASSERT_EQ(gphase.getSpecialization().serialize(), "GlobalPhase{phi:[f64]}{}{}");
}

TEST(DecomposableOpInterfaceTests, ControlledGlobalPhaseOp) {
    std::string moduleStr = R"mlir(
module {
  %angle = arith.constant 3.1 : f64
  %true = arith.constant true
  %q0 = qref.alloc_qb : !qref.bit
  qref.gphase(%angle) ctrls (%q0) ctrlvals (%true) : ctrls !qref.bit
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp gphase = *module->getOps<GlobalPhaseOp>().begin();

    ASSERT_EQ(gphase.getOperatorName(), "GlobalPhase");
    ASSERT_TRUE(gphase.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {
        {"phi", {mlir::Float64Type::get(&context)}}};
    ASSERT_EQ(gphase.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {};
    ASSERT_EQ(gphase.getWireLens(), expectedWires);

    ASSERT_EQ(gphase.getStaticData().size(), 0);

    // Controlled unitary: the control wire is folded into the id (control-outermost).
    ASSERT_EQ(gphase.getSpecialization().serialize(), "1C(GlobalPhase){phi:[f64]}{}{}");
}

TEST(DecomposableOpInterfaceTests, QubitUnitaryOp) {
    std::string moduleStr = R"mlir(
module {
  %matrix = "test.op"() : () -> tensor<4x4xcomplex<f64>>
  %q0 = qref.alloc_qb : !qref.bit
  %q1 = qref.alloc_qb : !qref.bit
  %q2 = qref.alloc_qb : !qref.bit
  qref.unitary(%matrix : tensor<4x4xcomplex<f64>>) %q0, %q1 ctrls(%q2) : !qref.bit, !qref.bit ctrls !qref.bit
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    test::registerTestDialect(registry);
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp unitary = *module->getOps<QubitUnitaryOp>().begin();

    ASSERT_EQ(unitary.getOperatorName(), "QubitUnitary");
    ASSERT_TRUE(unitary.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {
        {"U",
         {mlir::RankedTensorType::get({4, 4},
                                      mlir::ComplexType::get(mlir::Float64Type::get(&context)))}}};
    ASSERT_EQ(unitary.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"wires", 2}};
    ASSERT_EQ(unitary.getWireLens(), expectedWires);

    ASSERT_EQ(unitary.getStaticData().size(), 0);

    ASSERT_EQ(unitary.getSpecialization().serialize(),
              "1C(QubitUnitary){U:[tensor<4x4xcomplex<f64>>]}{wires:2}{}");
}

TEST(DecomposableOpInterfaceTests, OperatorOpQubits) {
    std::string moduleStr = R"mlir(
module {
  %angle = arith.constant 3.1 : f64
  %flag = arith.constant 0 : i1
  %index = arith.constant 5 : i64
  %q0 = qref.alloc_qb : !qref.bit
  %q1 = qref.alloc_qb : !qref.bit
  qref.operator "testInterfaceOp"(%flag: i1, %angle: f64, %index: i64) qubits(%q0, %q1) static_data = {"myStaticArray"=[1,2,3], "myStaticString"="Test", "myStaticInt"=4} param_map = {flag = [0], angle = [1], index = [2]} qubit_map = {wire1 = [1], wire2 = [0, 1], empty = []}
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    auto operators = module->getOps<OperatorOp>();
    DecomposableOp op = *operators.begin();

    ASSERT_EQ(op.getOperatorName(), "testInterfaceOp");
    ASSERT_TRUE(op.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {
        {"flag", {mlir::IntegerType::get(&context, 1)}},
        {"angle", {mlir::Float64Type::get(&context)}},
        {"index", {mlir::IntegerType::get(&context, 64)}}};
    ASSERT_EQ(op.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"empty", 0}, {"wire1", 1}, {"wire2", 2}};
    ASSERT_EQ(op.getWireLens(), expectedWires);

    IntegerType i64 = IntegerType::get(&context, 64);
    llvm::SmallVector<mlir::Attribute> arr({
        mlir::IntegerAttr::get(i64, 1),
        mlir::IntegerAttr::get(i64, 2),
        mlir::IntegerAttr::get(i64, 3),
    });
    mlir::NamedAttribute arrAttr(mlir::StringAttr::get(&context, "myStaticArray"),
                                 mlir::ArrayAttr::get(&context, arr));

    mlir::NamedAttribute stringAttr(mlir::StringAttr::get(&context, "myStaticString"),
                                    mlir::StringAttr::get(&context, "Test"));

    mlir::NamedAttribute intAttr(mlir::StringAttr::get(&context, "myStaticInt"),
                                 mlir::IntegerAttr::get(i64, 4));
    mlir::DictionaryAttr expectedStaticData =
        mlir::DictionaryAttr::get(&context, {arrAttr, stringAttr, intAttr});
    ASSERT_EQ(op.getStaticData(), expectedStaticData);

    ASSERT_EQ(op.getSpecialization().serialize(),
              "testInterfaceOp{angle:[f64],flag:[i1],index:[i64]}{empty:0,wire1:1,wire2:2}{"
              "myStaticArray = [1, 2, 3], myStaticInt = 4 : i64, myStaticString = \"Test\"}");
}

TEST(DecomposableOpInterfaceTests, OperatorOpDistinguishesGenericAndControlWorkWires) {
    std::string moduleStr = R"mlir(
module {
  %true = arith.constant true
  %q0 = qref.alloc_qb : !qref.bit
  %generic_work = qref.alloc_qb : !qref.bit
  %ctrl_work = qref.alloc_qb : !qref.bit
  %ctrl = qref.alloc_qb : !qref.bit
  qref.operator "MultiControlledX"() qubits(%q0, %generic_work, %ctrl_work)
      ctrls(%ctrl) ctrl_vals(%true)
      static_data = {ctrl_work_wire_type = "zeroed", work_wire_type = "borrowed"}
      param_map = {}
      qubit_map = {ctrl_work_wires = [2], wires = [0], work_wires = [1]}
}
    )mlir";

    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    auto operatorOp = *module->getOps<OperatorOp>().begin();
    DecomposableOp op = operatorOp;
    catalyst::qref::WireLens expectedWires = {
        {"ctrl_work_wires", 1}, {"wires", 1}, {"work_wires", 1}};

    ASSERT_EQ(op.getWireLens(), expectedWires);
    ASSERT_EQ(cast<QuantumGate>(op.getOperation()).getNonCtrlQubitOperands().size(), 3u);
    ASSERT_TRUE(op.isModifiable());
    ASSERT_EQ(op.getSpecialization().serialize(),
              "1C(MultiControlledX){}{ctrl_work_wires:1,wires:1,work_wires:1}{"
              "ctrl_work_wire_type = \"zeroed\", work_wire_type = \"borrowed\"}");
}

TEST(DecomposableOpInterfaceTests, OperatorOpGOIDTypeConflict) {
    std::string moduleStr = R"mlir(
module {
  %op0 = "test.op0"() : () -> tensor<f64>
  %op1 = "test.op1"() : () -> f64
  %q0 = qref.alloc_qb : !qref.bit
  %q1 = qref.alloc_qb : !qref.bit
  qref.operator "testOperator"(%op0: tensor<f64>) qubits(%q0, %q1) param_map = {op=[0]} qubit_map = {wire1=[0], wire2=[1]}
  qref.operator "testOperator"(%op1: f64) qubits(%q0, %q1) param_map = {op=[0]} qubit_map = {wire1=[0], wire2=[1]}
}
    )mlir";
    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    test::registerTestDialect(registry);
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    // Obtain DecomposableOp from the two OperatorOps being compared
    std::array<DecomposableOp, 2> ops;
    int i = 0;
    for (auto op : module->getOps<OperatorOp>()) {
        ops[i] = op;
        i++;
    }

    // Ensure the two ops do not have the same GOID
    ASSERT_TRUE(ops[0].isModifiable());
    ASSERT_TRUE(ops[1].isModifiable());
    ASSERT_NE(ops[0].getSpecialization().serialize(), ops[1].getSpecialization().serialize());
}

TEST(DecomposableOpInterfaceTests, OperatorOpQureg) {
    std::string moduleStr = R"mlir(
func.func @testfunc(%first : tensor<1xi64>, %secondthird : tensor<2xi64>) {
  %angle = arith.constant 3.1 : f64
  %flag = arith.constant 0 : i1
  %index = arith.constant 5 : i64

  %reg = qref.alloc(4) : !qref.reg<4>

  qref.operator "testOperatorQureg"(%flag: i1, %angle: f64, %index: i64) quregs(%reg : !qref.reg<4>) indices(%first: tensor<1xi64>, %secondthird: tensor<2xi64>) static_data={"myStaticArray"=[4,2.4,4], "myStaticString"="string", "myStaticInt"=8} param_map = {angle=[1], index=[2], flag=[0]} qubit_map = {a_reg=[1], empty=[], z_reg=[0, 1]}
  return
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp op;
    module->walk([&](OperatorOp walkOp) { op = walkOp; });

    ASSERT_EQ(op.getOperatorName(), "testOperatorQureg");
    ASSERT_TRUE(op.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {
        {"flag", {mlir::IntegerType::get(&context, 1)}},
        {"angle", {mlir::Float64Type::get(&context)}},
        {"index", {mlir::IntegerType::get(&context, 64)}}};
    ASSERT_EQ(op.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"a_reg", 2}, {"empty", 0}, {"z_reg", 3}};
    ASSERT_EQ(op.getWireLens(), expectedWires);

    IntegerType i64 = IntegerType::get(&context, 64);
    Float64Type f64 = mlir::Float64Type::get(&context);
    llvm::SmallVector<mlir::Attribute> arr({
        mlir::IntegerAttr::get(i64, 4),
        mlir::FloatAttr::get(f64, 2.4),
        mlir::IntegerAttr::get(i64, 4),
    });
    mlir::NamedAttribute arrAttr(mlir::StringAttr::get(&context, "myStaticArray"),
                                 mlir::ArrayAttr::get(&context, arr));

    mlir::NamedAttribute stringAttr(mlir::StringAttr::get(&context, "myStaticString"),
                                    mlir::StringAttr::get(&context, "string"));

    mlir::NamedAttribute intAttr(mlir::StringAttr::get(&context, "myStaticInt"),
                                 mlir::IntegerAttr::get(i64, 8));
    mlir::DictionaryAttr expectedStaticData =
        mlir::DictionaryAttr::get(&context, {arrAttr, stringAttr, intAttr});
    ASSERT_EQ(op.getStaticData(), expectedStaticData);

    ASSERT_EQ(op.getSpecialization().serialize(),
              "testOperatorQureg{angle:[f64],flag:[i1],index:[i64]}{a_reg:2,empty:0,z_reg:3}{"
              "myStaticArray = [4, 2.400000e+00, 4], myStaticInt = 8 : i64, "
              "myStaticString = \"string\"}");
}

TEST(DecomposableOpInterfaceTests, OperatorOpUID) {
    std::string moduleStr = R"mlir(
func.func @testfunc(%first : tensor<1xi64>, %secondthird : tensor<2xi64>) {
  %angle = arith.constant 3.1 : f64
  %flag = arith.constant 0 : i1
  %index = arith.constant 5 : i64

  %reg = qref.alloc(4) : !qref.reg<4>

  qref.operator "testOperatorUID"(%flag: i1, %angle: f64, %index: i64)
    UID(248) quregs(%reg : !qref.reg<4>) indices(%first: tensor<1xi64>, %secondthird: tensor<2xi64>) param_map = {flag=[0], angle=[1], index=[2]} qubit_map = {reg=[0, 1]}
  return
}
    )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp op;
    module->walk([&](OperatorOp walkOp) { op = walkOp; });

    ASSERT_EQ(op.getOperatorName(), "testOperatorUID");
    ASSERT_TRUE(op.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {
        {"flag", {mlir::IntegerType::get(&context, 1)}},
        {"angle", {mlir::Float64Type::get(&context)}},
        {"index", {mlir::IntegerType::get(&context, 64)}}};
    ASSERT_EQ(op.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"reg", 3}};
    ASSERT_EQ(op.getWireLens(), expectedWires);

    ASSERT_EQ(op.getStaticData(), mlir::DictionaryAttr::get(&context, {}));

    ASSERT_EQ(op.getSpecialization().serialize(),
              "testOperatorUID{angle:[f64],flag:[i1],index:[i64]}{reg:3}{}[248]");
}

TEST(DecomposableOpInterfaceTests, OperatorOpMultiIndexedParams) {
    std::string moduleStr = R"mlir(
        module {
          %arg1 = arith.constant 1.0 : f64
          %arg2 = "test.op0"() : () -> tensor<2xi64>
          %arg3 = arith.constant 3.0 : f64
          %q0 = qref.alloc_qb : !qref.bit
          qref.operator "testInterfaceOp"(%arg1: f64, %arg2: tensor<2xi64>, %arg3: f64) qubits(%q0) param_map = {multi_index_param=[0, 1, 2]} qubit_map = {wire1 = [0]}
        }
            )mlir";

    // Parsing boilerplate
    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    test::registerTestDialect(registry);
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    auto operators = module->getOps<OperatorOp>();
    DecomposableOp op = *operators.begin();

    ASSERT_EQ(op.getOperatorName(), "testInterfaceOp");
    ASSERT_TRUE(op.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {
        {"multi_index_param",
         {mlir::Float64Type::get(&context),
          mlir::RankedTensorType::get({2}, mlir::IntegerType::get(&context, 64)),
          mlir::Float64Type::get(&context)}}};

    ASSERT_EQ(op.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"wire1", 1}};
    ASSERT_EQ(op.getWireLens(), expectedWires);

    ASSERT_EQ(op.getStaticData(), mlir::DictionaryAttr::get(&context, {}));

    ASSERT_EQ(op.getSpecialization().serialize(),
              "testInterfaceOp{multi_index_param:[f64,tensor<2xi64>,f64]}{wire1:1}{}");
}

TEST(DecomposableOpInterfaceTests, MeasurementOpQubits) {
    std::string moduleStr = R"mlir(
module {
  %q0 = qref.alloc_qb : !qref.bit
  %q1 = qref.alloc_qb : !qref.bit
  %m = qref.measurement "PauliMeasure"() qubits(%q0, %q1)
      static_data = {pauli_word = "XY"}
      qubit_map = {wires = [0, 1]}
      : (i1)
}
    )mlir";

    DialectRegistry registry;
    registry.insert<QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp op = *module->getOps<MeasurementOp>().begin();

    ASSERT_EQ(op.getOperatorName(), "PauliMeasure");
    ASSERT_FALSE(op.isModifiable());
    ASSERT_FALSE(op.getSpecializationUID().has_value());

    ASSERT_TRUE(op.getDynamicShape().empty());

    catalyst::qref::WireLens expectedWires = {{"wires", 2}};
    ASSERT_EQ(op.getWireLens(), expectedWires);

    mlir::NamedAttribute pauliWord(mlir::StringAttr::get(&context, "pauli_word"),
                                   mlir::StringAttr::get(&context, "XY"));
    ASSERT_EQ(op.getStaticData(), mlir::DictionaryAttr::get(&context, {pauliWord}));

    ASSERT_EQ(op.getSpecialization().serialize(), "PauliMeasure{}{wires:2}{pauli_word = \"XY\"}");
}

TEST(DecomposableOpInterfaceTests, MeasurementOpMultiParams) {
    std::string moduleStr = R"mlir(
module {
  %angle = arith.constant 3.1 : f64
  %flag = arith.constant 0 : i1
  %index = arith.constant 5 : i64
  %q0 = qref.alloc_qb : !qref.bit
  %q1 = qref.alloc_qb : !qref.bit
  %m = qref.measurement "MeasureMultiParams"(%flag: i1, %angle: f64, %index: i64) qubits(%q0, %q1)
      param_map = {flag = [0], angle = [1], index = [2]} qubit_map = {wires = [0, 1]}
      : (i1)
}
    )mlir";

    DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp op = *module->getOps<MeasurementOp>().begin();

    ASSERT_EQ(op.getOperatorName(), "MeasureMultiParams");
    ASSERT_FALSE(op.isModifiable());

    catalyst::qref::DynamicShape expectedDynamicShape = {
        {"flag", {mlir::IntegerType::get(&context, 1)}},
        {"angle", {mlir::Float64Type::get(&context)}},
        {"index", {mlir::IntegerType::get(&context, 64)}}};
    ASSERT_EQ(op.getDynamicShape(), expectedDynamicShape);

    catalyst::qref::WireLens expectedWires = {{"wires", 2}};
    ASSERT_EQ(op.getWireLens(), expectedWires);

    ASSERT_EQ(op.getSpecialization().serialize(),
              "MeasureMultiParams{angle:[f64],flag:[i1],index:[i64]}{wires:2}{}");
}

TEST(DecomposableOpInterfaceTests, MeasurementOpQureg) {
    std::string moduleStr = R"mlir(
func.func @testfunc(%wires : tensor<2xi64>) {
  %reg = qref.alloc(4) : !qref.reg<4>
  %m = qref.measurement "MeasureQreg"() quregs(%reg : !qref.reg<4>) indices(%wires: tensor<2xi64>)
      qubit_map = {wires = [0]}
      : (i1)
  return
}
    )mlir";

    DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect, QRefDialect>();
    MLIRContext context(registry);
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(moduleStr, config);

    DecomposableOp op;
    module->walk([&](MeasurementOp walkOp) { op = walkOp; });

    ASSERT_EQ(op.getOperatorName(), "MeasureQreg");
    ASSERT_FALSE(op.isModifiable());
    ASSERT_FALSE(op.getSpecializationUID().has_value());

    catalyst::qref::WireLens expectedWires = {{"wires", 2}};
    ASSERT_EQ(op.getWireLens(), expectedWires);

    ASSERT_EQ(op.getSpecialization().serialize(), "MeasureQreg{}{wires:2}{}");
}
