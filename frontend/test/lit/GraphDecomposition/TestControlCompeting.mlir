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

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=C(V)=1.0})' %s | FileCheck %s --check-prefixes=ALL,CALL

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{inline-rule-body gate-set=C(V)=1.0})' %s | FileCheck %s --check-prefixes=ALL,INLINE

// ALL-LABEL: func.func @competing(
// ALL-SAME:  %[[Q:.*]]: !quantum.bit, %[[C:.*]]: !quantum.bit
func.func @competing(%ctrl: !quantum.bit, %q: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
  %true = arith.constant true

  // CALL: %[[OQ:.*]]:2 = call @dedicated_0(%[[Q]], %[[C]])
  // CALL: return %[[OQ]]#0, %[[OQ]]#1

  // INLINE: %[[O:.*]], %[[OC:.*]] = quantum.custom "V"() %[[Q]] ctrls(%[[C]]) ctrlvals(%{{.*}}) : !quantum.bit ctrls !quantum.bit
  // INLINE-NOT: quantum.custom "V"
  // INLINE: return %[[O]], %[[OC]]

  %out, %outc = quantum.custom "U"() %q ctrls(%ctrl) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  return %out, %outc : !quantum.bit, !quantum.bit
}

// Pathway 1: C(U) -> C(V) (cost 1).
func.func private @dedicated(%q: !quantum.bit, %ctrl: !quantum.bit) -> (!quantum.bit, !quantum.bit) attributes {
    target_gate = #quantum.op_specialization<"U", wires = [wires: 1], ctrls = 1>,
    resources = {operations = [[#quantum.op_specialization<"V", wires = [wires: 1], ctrls = 1>, 1]]} } {
  %true = arith.constant true
  %o, %oc = quantum.custom "V"() %q ctrls(%ctrl) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  return %o, %oc : !quantum.bit, !quantum.bit
}

// Pathway 2: C(U) -> C(V) C(V) (cost 2).
func.func private @distribute(%q: !quantum.bit, %ctrl: !quantum.bit) -> (!quantum.bit, !quantum.bit) attributes {
    target_gate = #quantum.op_specialization<"U", wires = [wires: 1], ctrls = 1>,
    resources = {operations = [[#quantum.op_specialization<"V", wires = [wires: 1], ctrls = 1>, 2]]} } {
  %true = arith.constant true
  %a, %ac = quantum.custom "V"() %q ctrls(%ctrl) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  %b, %bc = quantum.custom "V"() %a ctrls(%ac) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  return %b, %bc : !quantum.bit, !quantum.bit
}

// CALL: func.func private @dedicated_0
