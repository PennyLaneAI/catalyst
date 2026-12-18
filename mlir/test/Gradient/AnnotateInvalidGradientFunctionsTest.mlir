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

// RUN: quantum-opt %s --annotate-invalid-gradient-functions | FileCheck %s

// A mid-circuit measurement at the bottom of a 10-deep call chain, with callees listed
// before their callers. This is the order that detensorize-function-boundary leaves nested
// jitted calls in, e.g. for Qrisp programs.
// Every function in the chain must be annotated. Depths of 10 and more used to exceed the
// greedy rewriter's default iteration limit and made the pass fail.

// CHECK-LABEL: func.func @level_9
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_9(%arg0: f64) -> f64 {
    %0 = quantum.alloc(1) : !quantum.reg
    %1 = quantum.extract %0[0] : !quantum.reg -> !quantum.bit
    %res, %2 = quantum.measure %1 : i1, !quantum.bit
    %3 = quantum.insert %0[0], %2 : !quantum.reg, !quantum.bit
    quantum.dealloc %3 : !quantum.reg
    return %arg0 : f64
}

// CHECK-LABEL: func.func @level_8
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_8(%arg0: f64) -> f64 {
    %0 = func.call @level_9(%arg0) : (f64) -> f64
    return %0 : f64
}

// CHECK-LABEL: func.func @level_7
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_7(%arg0: f64) -> f64 {
    %0 = func.call @level_8(%arg0) : (f64) -> f64
    return %0 : f64
}

// CHECK-LABEL: func.func @level_6
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_6(%arg0: f64) -> f64 {
    %0 = func.call @level_7(%arg0) : (f64) -> f64
    return %0 : f64
}

// CHECK-LABEL: func.func @level_5
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_5(%arg0: f64) -> f64 {
    %0 = func.call @level_6(%arg0) : (f64) -> f64
    return %0 : f64
}

// CHECK-LABEL: func.func @level_4
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_4(%arg0: f64) -> f64 {
    %0 = func.call @level_5(%arg0) : (f64) -> f64
    return %0 : f64
}

// CHECK-LABEL: func.func @level_3
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_3(%arg0: f64) -> f64 {
    %0 = func.call @level_4(%arg0) : (f64) -> f64
    return %0 : f64
}

// CHECK-LABEL: func.func @level_2
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_2(%arg0: f64) -> f64 {
    %0 = func.call @level_3(%arg0) : (f64) -> f64
    return %0 : f64
}

// CHECK-LABEL: func.func @level_1
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_1(%arg0: f64) -> f64 {
    %0 = func.call @level_2(%arg0) : (f64) -> f64
    return %0 : f64
}

// CHECK-LABEL: func.func @level_0
// CHECK-SAME: catalyst.invalidGradientOperation
func.func @level_0(%arg0: f64) -> f64 {
    %0 = func.call @level_1(%arg0) : (f64) -> f64
    return %0 : f64
}
