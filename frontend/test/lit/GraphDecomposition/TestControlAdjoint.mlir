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

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=C(Adjoint(H))=1.0,C(H)=1.0})' %s | FileCheck %s --check-prefixes=ALL,CALL

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{inline-rule-body gate-set=C(Adjoint(H))=1.0,C(H)=1.0})' %s | FileCheck %s --check-prefixes=ALL,INLINE

// GraphDecomposition only solves GOIDs reachable from an entry function.
func.func @entry(%ctrl: !quantum.bit, %q: !quantum.bit) attributes {llvm.emit_c_interface} {
  %0:2 = call @controlled_adjoint(%ctrl, %q) : (!quantum.bit, !quantum.bit) -> (!quantum.bit, !quantum.bit)
  %1:2 = call @plain_controlled(%ctrl, %q) : (!quantum.bit, !quantum.bit) -> (!quantum.bit, !quantum.bit)
  return
}

// ALL-LABEL: func.func @controlled_adjoint(
// ALL-SAME:  %[[Q:.*]]: !quantum.bit, %[[C:.*]]: !quantum.bit
func.func @controlled_adjoint(%ctrl: !quantum.bit, %q: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
  %true = arith.constant true
  // C(Adjoint(U)) takes the ctrl_adj_u rule -> two C(Adjoint(H)) (adj + ctrls)

  // CALL: %[[OQ:.*]]:2 = call @ctrl_adj_u_1(%[[Q]], %[[C]]) : (!quantum.bit, !quantum.bit) -> (!quantum.bit, !quantum.bit)
  // CALL: return %[[OQ]]#0, %[[OQ]]#1 : !quantum.bit, !quantum.bit

  // INLINE: %[[A:.*]], %[[AC:.*]] = quantum.custom "H"() %[[Q]] adj ctrls(%[[C]]) ctrlvals(%{{.*}}) : !quantum.bit ctrls !quantum.bit
  // INLINE: %[[B:.*]], %[[BC:.*]] = quantum.custom "H"() %[[A]] adj ctrls(%[[AC]]) ctrlvals(%{{.*}}) : !quantum.bit ctrls !quantum.bit
  // INLINE: return %[[B]], %[[BC]]
  %out, %outc = quantum.custom "U"() %q adj ctrls(%ctrl) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  return %out, %outc : !quantum.bit, !quantum.bit
}

// ALL-LABEL: func.func @plain_controlled(
// ALL-SAME:  %[[Q:.*]]: !quantum.bit, %[[C:.*]]: !quantum.bit
func.func @plain_controlled(%ctrl: !quantum.bit, %q: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
  %true = arith.constant true
  // C(U) (no adjoint) is a distinct node: it takes ctrl_u -> a single non-adjoint C(H)

  // CALL: %[[OQ:.*]]:2 = call @ctrl_u_0(%[[Q]], %[[C]]) : (!quantum.bit, !quantum.bit) -> (!quantum.bit, !quantum.bit)
  // CALL: return %[[OQ]]#0, %[[OQ]]#1 : !quantum.bit, !quantum.bit

  // INLINE: %[[O:.*]], %[[OC:.*]] = quantum.custom "H"() %[[Q]] ctrls(%[[C]]) ctrlvals(%{{.*}}) : !quantum.bit ctrls !quantum.bit
  // INLINE-NOT: adj
  // INLINE: return %[[O]], %[[OC]]
  %out, %outc = quantum.custom "U"() %q ctrls(%ctrl) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  return %out, %outc : !quantum.bit, !quantum.bit
}

// C(Adjoint(U)) -> two C(Adjoint(H)).
func.func private @ctrl_adj_u(%q: !quantum.bit, %ctrl: !quantum.bit) -> (!quantum.bit, !quantum.bit) attributes {
    target_gate = #quantum.op_specialization<"U", wires = [wires: 1], adjoint, ctrls = 1>,
    resources = {operations = [[#quantum.op_specialization<"H", wires = [wires: 1], adjoint, ctrls = 1>, 2]]} } {
  %true = arith.constant true
  %a, %ac = quantum.custom "H"() %q adj ctrls(%ctrl) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  %b, %bc = quantum.custom "H"() %a adj ctrls(%ac) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  return %b, %bc : !quantum.bit, !quantum.bit
}

// C(U) -> a single C(H).
func.func private @ctrl_u(%q: !quantum.bit, %ctrl: !quantum.bit) -> (!quantum.bit, !quantum.bit) attributes {
    target_gate = #quantum.op_specialization<"U", wires = [wires: 1], ctrls = 1>,
    resources = {operations = [[#quantum.op_specialization<"H", wires = [wires: 1], ctrls = 1>, 1]]} } {
  %true = arith.constant true
  %o, %oc = quantum.custom "H"() %q ctrls(%ctrl) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  return %o, %oc : !quantum.bit, !quantum.bit
}

// CALL: func.func private @ctrl_u_0(%arg0: !quantum.bit, %arg1: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
// CALL:   %[[T:.*]] = arith.constant true
// CALL:   %[[O:.*]], %[[OC:.*]] = quantum.custom "H"() %arg0 ctrls(%arg1) ctrlvals(%[[T]]) : !quantum.bit ctrls !quantum.bit
// CALL:   return %[[O]], %[[OC]] : !quantum.bit, !quantum.bit
//
// CALL: func.func private @ctrl_adj_u_1(%arg0: !quantum.bit, %arg1: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
// CALL:   %[[T:.*]] = arith.constant true
// CALL:   %[[O:.*]], %[[OC:.*]] = quantum.custom "H"() %arg0 adj ctrls(%arg1) ctrlvals(%[[T]]) : !quantum.bit ctrls !quantum.bit
// CALL:   %[[O1:.*]], %[[OC1:.*]] = quantum.custom "H"() %[[O]] adj ctrls(%[[OC]]) ctrlvals(%[[T]]) : !quantum.bit ctrls !quantum.bit
// CALL:   return %[[O1]], %[[OC1]] : !quantum.bit, !quantum.bit
