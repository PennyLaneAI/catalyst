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

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=C(Hadamard)=1.0})' %s | FileCheck %s --check-prefixes=ALL,CALL

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{inline-rule-body gate-set=C(Hadamard)=1.0})' %s | FileCheck %s --check-prefixes=ALL,INLINE

// ALL-LABEL: func.func @distribute_region(
// ALL-SAME:  %[[Q:.*]]: !quantum.bit, %[[C:.*]]: !quantum.bit
func.func @distribute_region(%ctrl: !quantum.bit, %q: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
  %true = arith.constant true

  // CALL: %[[OQ:.*]]:2 = call @ctrl_u_0(%{{.*}}, %[[Q]], %[[C]])
  // CALL: return %[[OQ]]#0, %[[OQ]]#1

  // INLINE-NOT: quantum.ctrl
  // INLINE: %[[A:.*]], %[[AC:.*]] = quantum.custom "Hadamard"() %[[Q]] ctrls(%[[C]]) ctrlvals(%{{.*}}) : !quantum.bit ctrls !quantum.bit
  // INLINE: %[[B:.*]], %[[BC:.*]] = quantum.custom "Hadamard"() %[[A]] ctrls(%[[AC]]) ctrlvals(%{{.*}}) : !quantum.bit ctrls !quantum.bit
  // INLINE: return %[[B]], %[[BC]]
  %out, %outc = quantum.custom "U"() %q ctrls(%ctrl) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
  return %out, %outc : !quantum.bit, !quantum.bit
}

// C(U) via distribution: reintroduce the control over the base decomposition of U (H; H).
func.func private @ctrl_u(%q: !quantum.bit, %ctrl: !quantum.bit, %cv: i1)
    -> (!quantum.bit, !quantum.bit) attributes {
    target_gate = #quantum.op_specialization<"U", wires = [wires: 1], ctrls = 1>,
    resources = {operations = [[#quantum.op_specialization<"Hadamard", wires = [wires: 1], ctrls = 1>, 2]]} } {
  %oc, %oq = quantum.ctrl(%ctrl) ctrlvals(%cv) (%q) : !quantum.bit -> !quantum.bit {
  ^bb0(%arg0: !quantum.bit):
    %a = quantum.custom "Hadamard"() %arg0 : !quantum.bit
    %b = quantum.custom "Hadamard"() %a : !quantum.bit
    quantum.yield %b : !quantum.bit
  }
  return %oq, %oc : !quantum.bit, !quantum.bit
}

// CALL: func.func private @ctrl_u_0
// CALL-NOT: quantum.ctrl
