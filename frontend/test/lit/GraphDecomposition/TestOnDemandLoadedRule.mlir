// Copyright 2026 Xanadu Quantum Technologies Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=RZ=1.0,GlobalPhase=1.0})' %s | FileCheck %s --implicit-check-not=@__builtin_to_rz_gp

// S needs on-demand rules, and its rule produces a PhaseShift. The module already has the builtin
// `to_rz_gp` rule of PhaseShift, with the same target, name and resources, so the frontend must
// recognize it from the compiler's description and not trace it again.
func.func private @loaded_to_rz_gp(%theta: f64, %q: !quantum.bit) -> !quantum.bit attributes {
  target_gate = #quantum.op_specialization<"PhaseShift", params = [0: f64], wires = [wires: 1]>,
  frontend_name = "to_rz_gp",
  resources = {operations = [
    [#quantum.op_specialization<"GlobalPhase", params = [phi: f64]>, 1],
    [#quantum.op_specialization<"RZ", params = [0: f64], wires = [wires: 1]>, 1]
  ]}
} {
  %out = quantum.custom "RZ"(%theta) %q : !quantum.bit
  %negative_half = arith.constant -0.5 : f64
  %phase = arith.mulf %theta, %negative_half : f64
  quantum.gphase(%phase)
  return %out : !quantum.bit
}

// CHECK-LABEL: func.func @circuit
// CHECK-NOT: quantum.custom "S"
// CHECK: quantum.dealloc
// CHECK: call @loaded_to_rz_gp
func.func @circuit() attributes {quantum.node} {
  %r = quantum.alloc(1) : !quantum.reg
  %q = quantum.extract %r[0] : !quantum.reg -> !quantum.bit
  %out = quantum.custom "S"() %q : !quantum.bit
  %r0 = quantum.insert %r[0], %out : !quantum.reg, !quantum.bit
  quantum.dealloc %r0 : !quantum.reg
  return
}
