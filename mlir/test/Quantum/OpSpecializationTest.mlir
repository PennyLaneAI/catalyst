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

// RUN: quantum-opt %s --split-input-file --verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func private @specializations()
// CHECK-SAME: custom = #quantum.op_specialization<"RX", params = [0: f64], wires = [wires: 1]>
// CHECK-SAME: dynamic = #quantum.op_specialization<"Measure", wires = [wires: ?]>
// CHECK-SAME: modified = #quantum.op_specialization<"RX", params = [0: f64], wires = [wires: 1], adjoint, ctrls = 2, borrowed_work_wires = 1>
// CHECK-SAME: no_wires = #quantum.op_specialization<"GlobalPhase", params = [phi: f64]>
// CHECK-SAME: operator = #quantum.op_specialization<"MyOp", params = [zeta: f64, alpha: (tensor<2xf64>, i64)], wires = [a: 2, x: 1], static = {label = "hi"}, uid = 7>
func.func private @specializations() attributes {
    custom = #quantum.op_specialization<"RX", params = [0: f64], wires = [wires: 1]>,
    modified = #quantum.op_specialization<"RX", params = [0: f64], wires = [wires: 1], adjoint, ctrls = 2, borrowed_work_wires = 1>,
    no_wires = #quantum.op_specialization<"GlobalPhase", params = [phi: f64]>,
    operator = #quantum.op_specialization<"MyOp", uid = 7, static = {label = "hi"}, wires = [x: 1, a: 2], params = [zeta: f64, alpha: (tensor<2xf64>, i64)]>,
    dynamic = #quantum.op_specialization<"Measure", wires = [wires: ?]>
}

// -----

// expected-error @+1 {{unknown operator specialization field 'colour'}}
func.func private @unknown_field() attributes {spec = #quantum.op_specialization<"X", colour = 1>}

// -----

// expected-error @+1 {{'ctrls' appears more than once}}
func.func private @repeated_field() attributes {spec = #quantum.op_specialization<"X", ctrls = 1, ctrls = 2>}

// -----

// expected-error @+1 {{control work wires must be given as a modifier}}
func.func private @work_wires_as_wires() attributes {spec = #quantum.op_specialization<"X", wires = [ctrl_work_wires: 1]>}

// -----

// expected-error @+1 {{parameter 'a' appears more than once}}
func.func private @repeated_param() attributes {spec = #quantum.op_specialization<"X", params = [a: f64, a: f64]>}
