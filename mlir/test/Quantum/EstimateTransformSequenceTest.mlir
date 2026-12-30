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

// RUN: quantum-opt -estimate-transform-sequence --split-input-file -verify-diagnostics %s -o /dev/null | FileCheck %s --implicit-check-not=quantum_operations_detailed
// RUN: quantum-opt -estimate-transform-sequence=detailed-operations --split-input-file -verify-diagnostics %s -o /dev/null | FileCheck %s --check-prefix=DETAILED

// A graph-decomposition pass is projected without being applied.

// CHECK:      "level": 0
// CHECK-NEXT: "pass": null
// CHECK:        "decomposed": {
// CHECK:            "Toffoli": 1
// CHECK:      "level": 1
// CHECK-NEXT: "pass": "graph-decomposition"
// CHECK:        "decomposed": {
// CHECK:            "toffoli_to_clifford_t(Toffoli{}{wires:3}{})": 1
// CHECK:        "toffoli_to_clifford_t(Toffoli{}{wires:3}{})": {
// CHECK:            "CNOT": 6

// With `detailed-operations`, the operations of each level are also written by specialization.

// DETAILED:      "level": 0
// DETAILED:        "decomposed": {
// DETAILED:          "quantum_operations_detailed": {
// DETAILED-NEXT:       "Toffoli{}{wires:3}{}": 1
// DETAILED:      "level": 1
// DETAILED:        "toffoli_to_clifford_t(Toffoli{}{wires:3}{})": {
// DETAILED:          "quantum_operations_detailed": {
// DETAILED-NEXT:       "Adjoint(T){}{wires:1}{}": 3,
// DETAILED-NEXT:       "CNOT{}{wires:2}{}": 6,
// DETAILED-NEXT:       "Hadamard{}{wires:1}{}": 2,
// DETAILED-NEXT:       "T{}{wires:1}{}": 4
module {
  func.func public @decomposed() attributes {quantum.node} {
    %0 = quantum.alloc( 3) : !quantum.reg
    %1 = quantum.extract %0[ 0] : !quantum.reg -> !quantum.bit
    %2 = quantum.extract %0[ 1] : !quantum.reg -> !quantum.bit
    %3 = quantum.extract %0[ 2] : !quantum.reg -> !quantum.bit
    %4:3 = quantum.custom "Toffoli"() %1, %2, %3 : !quantum.bit, !quantum.bit, !quantum.bit
    %5 = quantum.insert %0[ 0], %4#0 : !quantum.reg, !quantum.bit
    %6 = quantum.insert %5[ 1], %4#1 : !quantum.reg, !quantum.bit
    %7 = quantum.insert %6[ 2], %4#2 : !quantum.reg, !quantum.bit
    quantum.dealloc %7 : !quantum.reg
    return
  }

  func.func private @toffoli_to_clifford_t(%q: !quantum.bit) -> !quantum.bit attributes {
      target_gate = #quantum.op_specialization<"Toffoli", wires = [wires: 3]>,
      resources = {operations = [[#quantum.op_specialization<"T", wires = [wires: 1], adjoint>, 3], [#quantum.op_specialization<"CNOT", wires = [wires: 2]>, 6], [#quantum.op_specialization<"Hadamard", wires = [wires: 1]>, 2], [#quantum.op_specialization<"T", wires = [wires: 1]>, 4]]}} {
    return %q : !quantum.bit
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.op<"builtin.module">) {
      %0 = transform.apply_registered_pass "graph-decomposition" with options = {"gate-set" = ["CNOT=1.0", "Hadamard=1.0", "T=1.0", "Adjoint(T)=1.0"]} to %arg0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      transform.yield
    }
  }
}

// -----

// Loop and branch hints, and loops with an unknown number of iterations, are kept by the
// projection.

// CHECK:      "level": 1
// CHECK:        "for_loop_1": {
// CHECK:              "toffoli_to_clifford_t(Toffoli{}{wires:3}{})": 1
// CHECK:        "hinted": {
// CHECK:            "dynamic": {
// CHECK-NEXT:         "dyn_for_loop_1": "{{0x[0-9a-f]+}}"
// CHECK:            "static": {
// CHECK-NEXT:         "for_loop_1": 2.5
// CHECK-NEXT:         "toffoli_to_clifford_t(Toffoli{}{wires:3}{})": 0.25
module {
  func.func public @hinted(%a: !quantum.bit, %b: !quantum.bit, %c: !quantum.bit, %n: index, %m: index, %cond: i1) attributes {quantum.node} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %q:3 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %a, %y = %b, %z = %c) -> (!quantum.bit, !quantum.bit, !quantum.bit) {
      %t:3 = quantum.custom "Toffoli"() %x, %y, %z : !quantum.bit, !quantum.bit, !quantum.bit
      scf.yield %t#0, %t#1, %t#2 : !quantum.bit, !quantum.bit, !quantum.bit
    } {catalyst.estimated_iterations = 2.5 : f64}
    %p = scf.for %i = %c0 to %m step %c1 iter_args(%x = %q#0) -> (!quantum.bit) {
      %t = quantum.custom "T"() %x : !quantum.bit
      scf.yield %t : !quantum.bit
    }
    %r:3 = scf.if %cond -> (!quantum.bit, !quantum.bit, !quantum.bit) {
      %t:3 = quantum.custom "Toffoli"() %p, %q#1, %q#2 : !quantum.bit, !quantum.bit, !quantum.bit
      scf.yield %t#0, %t#1, %t#2 : !quantum.bit, !quantum.bit, !quantum.bit
    } else {
      scf.yield %p, %q#1, %q#2 : !quantum.bit, !quantum.bit, !quantum.bit
    } {catalyst.estimated_probability = 0.25 : f64}
    return
  }

  func.func private @toffoli_to_clifford_t(%q: !quantum.bit) -> !quantum.bit attributes {
      target_gate = #quantum.op_specialization<"Toffoli", wires = [wires: 3]>,
      resources = {operations = [[#quantum.op_specialization<"T", wires = [wires: 1], adjoint>, 3], [#quantum.op_specialization<"CNOT", wires = [wires: 2]>, 6], [#quantum.op_specialization<"Hadamard", wires = [wires: 1]>, 2], [#quantum.op_specialization<"T", wires = [wires: 1]>, 4]]}} {
    return %q : !quantum.bit
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.op<"builtin.module">) {
      %0 = transform.apply_registered_pass "graph-decomposition" with options = {"gate-set" = ["CNOT=1.0", "Hadamard=1.0", "T=1.0", "Adjoint(T)=1.0"]} to %arg0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      transform.yield
    }
  }
}

// -----

// A later graph-decomposition is projected onto the resources of the level before it: the CNOTs
// that the first decomposition leaves are decomposed by the second.

// CHECK:      "level": 3
// CHECK-NEXT: "pass": "graph-decomposition"
// CHECK:        "cnot_to_cz(CNOT{}{wires:2}{})": {
// CHECK:          "quantum_operations": {
// CHECK-NEXT:       "1": {
// CHECK-NEXT:         "Hadamard": 2
// CHECK:            "2": {
// CHECK-NEXT:         "CZ": 1
// CHECK:        "decomposed_twice": {
// CHECK:            "static": {
// CHECK-NEXT:         "toffoli_to_clifford_t(Toffoli{}{wires:3}{})": 1
// CHECK:          "quantum_operations": {
// CHECK-NEXT:       "1": {
// CHECK-NEXT:         "Hadamard": 1
// CHECK:        "toffoli_to_clifford_t(Toffoli{}{wires:3}{})": {
// CHECK:            "static": {
// CHECK-NEXT:         "cnot_to_cz(CNOT{}{wires:2}{})": 6
// CHECK:          "quantum_operations": {
// CHECK-NEXT:       "1": {
// CHECK-NEXT:         "Adjoint(T)": 3,
// CHECK-NEXT:         "Hadamard": 2,
// CHECK-NEXT:         "T": 4
// CHECK-NEXT:       }
// CHECK-NEXT:     }
module {
  func.func public @decomposed_twice() attributes {quantum.node} {
    %0 = quantum.alloc( 3) : !quantum.reg
    %1 = quantum.extract %0[ 0] : !quantum.reg -> !quantum.bit
    %2 = quantum.extract %0[ 1] : !quantum.reg -> !quantum.bit
    %3 = quantum.extract %0[ 2] : !quantum.reg -> !quantum.bit
    %4:3 = quantum.custom "Toffoli"() %1, %2, %3 : !quantum.bit, !quantum.bit, !quantum.bit
    %5 = quantum.custom "Hadamard"() %4#0 : !quantum.bit
    %6 = quantum.insert %0[ 0], %5 : !quantum.reg, !quantum.bit
    %7 = quantum.insert %6[ 1], %4#1 : !quantum.reg, !quantum.bit
    %8 = quantum.insert %7[ 2], %4#2 : !quantum.reg, !quantum.bit
    quantum.dealloc %8 : !quantum.reg
    return
  }

  func.func private @toffoli_to_clifford_t(%q: !quantum.bit) -> !quantum.bit attributes {
      target_gate = #quantum.op_specialization<"Toffoli", wires = [wires: 3]>,
      resources = {operations = [[#quantum.op_specialization<"T", wires = [wires: 1], adjoint>, 3], [#quantum.op_specialization<"CNOT", wires = [wires: 2]>, 6], [#quantum.op_specialization<"Hadamard", wires = [wires: 1]>, 2], [#quantum.op_specialization<"T", wires = [wires: 1]>, 4]]}} {
    return %q : !quantum.bit
  }

  func.func private @cnot_to_cz(%q: !quantum.bit) -> !quantum.bit attributes {
      target_gate = #quantum.op_specialization<"CNOT", wires = [wires: 2]>,
      resources = {operations = [[#quantum.op_specialization<"CZ", wires = [wires: 2]>, 1], [#quantum.op_specialization<"Hadamard", wires = [wires: 1]>, 2]]}} {
    return %q : !quantum.bit
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.op<"builtin.module">) {
      %0 = transform.apply_registered_pass "graph-decomposition" with options = {"gate-set" = ["CNOT=1.0", "Hadamard=1.0", "T=1.0", "Adjoint(T)=1.0"]} to %arg0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      %1 = transform.apply_registered_pass "symbol-dce" to %0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      %2 = transform.apply_registered_pass "graph-decomposition" with options = {"gate-set" = ["CZ=1.0", "Hadamard=1.0", "T=1.0", "Adjoint(T)=1.0"]} to %1 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      transform.yield
    }
  }
}

// -----

// A pass with a registered resource effect, such as symbol-dce, is estimated by its effect.

// CHECK:      "level": 1
// CHECK-NEXT: "pass": "symbol-dce"
// CHECK:        "registered_effect": {
// CHECK:            "Hadamard": 1
module {
  func.func public @registered_effect(%q: !quantum.bit) -> !quantum.bit attributes {quantum.node} {
    %0 = quantum.custom "Hadamard"() %q : !quantum.bit
    return %0 : !quantum.bit
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.op<"builtin.module">) {
      %0 = transform.apply_registered_pass "symbol-dce" to %arg0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      transform.yield
    }
  }
}

// -----

// Each level is written when it is reached, so the effects of the later passes do not change it.

// CHECK:      "level": 0
// CHECK:        "chained_effects": {
// CHECK:            "Hadamard": 1,
// CHECK-NEXT:       "T": 1
// CHECK:      "level": 1
// CHECK-NEXT: "pass": "to-ppr"
// CHECK:            "GlobalPhase": 2
// CHECK:            "PPR-pi/4": 3,
// CHECK-NEXT:       "PPR-pi/8": 1
// CHECK:      "level": 2
// CHECK-NEXT: "pass": "ppr-to-ppm"
// CHECK:          "alloc": 5,
// CHECK:            "GlobalPhase": 2,
// CHECK-NEXT:       "pbc.fabricate": 1
// CHECK:            "PPM": 4,
// CHECK-NEXT:       "PPR-pi/2": 4
// CHECK:            "PPM": 4
// CHECK:      "level": 3
// CHECK-NEXT: "pass": "combine-global-phases"
// CHECK:            "GlobalPhase": 1,
module {
  func.func public @chained_effects() attributes {quantum.node} {
    %q = quantum.alloc_qb : !quantum.bit
    %0 = quantum.custom "Hadamard"() %q : !quantum.bit
    %1 = quantum.custom "T"() %0 : !quantum.bit
    quantum.dealloc_qb %1 : !quantum.bit
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.op<"builtin.module">) {
      %0 = transform.apply_registered_pass "to-ppr" to %arg0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      %1 = transform.apply_registered_pass "ppr-to-ppm" to %0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      %2 = transform.apply_registered_pass "combine-global-phases" to %1 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      transform.yield
    }
  }
}

// -----

// A decomposition after a pass with a resource effect decomposes the operations that the effect
// keeps, such as the CNOT, and those that it adds, such as the S gates of gridsynth.

// CHECK:      "level": 2
// CHECK-NEXT: "pass": "graph-decomposition"
// CHECK:        "cnot_to_cz(CNOT{}{wires:2}{})": {
// CHECK:            "2": {
// CHECK-NEXT:         "CZ": 1
// CHECK:        "decomposition_after_effect": {
// CHECK:            "static": {
// CHECK-NEXT:         "cnot_to_cz(CNOT{}{wires:2}{})": 1,
// CHECK-NEXT:         "s_to_t(S{}{wires:1}{})": 15.96{{[0-9]+}}
// CHECK:          "quantum_operations": {
// CHECK-NEXT:       "0": {
// CHECK-NEXT:         "GlobalPhase": 1
// CHECK-NEXT:       },
// CHECK-NEXT:       "1": {
// CHECK-NEXT:         "Adjoint(S)": {{[0-9.]+}},
// CHECK-NEXT:         "Hadamard": {{[0-9.]+}},
// CHECK-NEXT:         "Identity": {{[0-9.]+}},
// CHECK-NEXT:         "PauliX": {{[0-9.]+}},
// CHECK-NEXT:         "PauliY": {{[0-9.]+}},
// CHECK-NEXT:         "PauliZ": {{[0-9.]+}},
// CHECK-NEXT:         "T": {{[0-9.]+}}
// CHECK-NEXT:       }
// CHECK-NEXT:     }
// CHECK:        "s_to_t(S{}{wires:1}{})": {
// CHECK:            "1": {
// CHECK-NEXT:         "T": 2
module {
  func.func public @decomposition_after_effect(%a: f64) attributes {quantum.node} {
    %r = quantum.alloc( 2) : !quantum.reg
    %q0 = quantum.extract %r[ 0] : !quantum.reg -> !quantum.bit
    %q1 = quantum.extract %r[ 1] : !quantum.reg -> !quantum.bit
    %0:2 = quantum.custom "CNOT"() %q0, %q1 : !quantum.bit, !quantum.bit
    %1 = quantum.custom "RZ"(%a) %0#1 : !quantum.bit
    %2 = quantum.insert %r[ 0], %0#0 : !quantum.reg, !quantum.bit
    %3 = quantum.insert %2[ 1], %1 : !quantum.reg, !quantum.bit
    quantum.dealloc %3 : !quantum.reg
    return
  }

  func.func private @cnot_to_cz(%q: !quantum.bit) -> !quantum.bit attributes {
      target_gate = #quantum.op_specialization<"CNOT", wires = [wires: 2]>,
      resources = {operations = [[#quantum.op_specialization<"CZ", wires = [wires: 2]>, 1], [#quantum.op_specialization<"Hadamard", wires = [wires: 1]>, 2]]}} {
    return %q : !quantum.bit
  }

  func.func private @s_to_t(%q: !quantum.bit) -> !quantum.bit attributes {
      target_gate = #quantum.op_specialization<"S", wires = [wires: 1]>,
      resources = {operations = [[#quantum.op_specialization<"T", wires = [wires: 1]>, 2]]}} {
    return %q : !quantum.bit
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.op<"builtin.module">) {
      %0 = transform.apply_registered_pass "gridsynth" with options = {"epsilon" = 1.0e-3 : f64} to %arg0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      %1 = transform.apply_registered_pass "graph-decomposition" with options = {"gate-set" = ["CZ=1.0", "Hadamard=1.0", "Adjoint(S)=1.0", "T=1.0", "Identity=1.0", "PauliX=1.0", "PauliY=1.0", "PauliZ=1.0", "GlobalPhase=1.0"]} to %0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      transform.yield
    }
  }
}

// -----

// Without a transform sequence, only level 0 is written.

// CHECK:      "level": 0
// CHECK:        "no_sequence": {
// CHECK-NOT:  "level": 1
func.func public @no_sequence() attributes {quantum.node} {
  return
}


// -----

module {
  func.func public @unregistered_pass() attributes {quantum.node} {
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.op<"builtin.module">) {
      // expected-error@+1 {{'not-a-pass' is not a registered pass}}
      %0 = transform.apply_registered_pass "not-a-pass" to %arg0 : (!transform.op<"builtin.module">) -> !transform.op<"builtin.module">
      transform.yield
    }
  }
}

// -----

module {
  func.func public @unsupported_transform() attributes {quantum.node} {
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.op<"builtin.module">) {
      // expected-error@+1 {{resource estimation only supports transform.apply_registered_pass}}
      transform.print %arg0 : !transform.op<"builtin.module">
      transform.yield
    }
  }
}
