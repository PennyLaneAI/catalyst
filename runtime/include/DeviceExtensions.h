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

/**
 * @file DeviceExtensions.h
 * Optional device features, offered as versioned plain-C function tables.
 *
 * Why: `QuantumDevice` is a C++ class of virtual methods, and a device library is built apart
 * from the runtime that loads it. A new virtual moves the vtable of every device library already
 * built, and the runtime cannot tell an old library from a new one. So a device has had no way
 * to offer an optional feature, such as mid-circuit feed-forward handed to the device as data,
 * without breaking every other device.
 *
 * How (device ABI 1, see `QuantumDevice.hpp`):
 * - `GENERATE_DEVICE_FACTORY` also exports `<Name>DeviceAbiVersion`. A library without it, which
 *   is every library built before device ABI 1, is version 0.
 * - `QuantumDevice::QueryInterface(name, min_version)` returns a table, or null. It is the last
 *   virtual, and the runtime calls it only on a library of version 1 or later.
 * - `__catalyst__rt__device_require(name, min_version)` returns the active device's table, or
 *   fails naming the table, the version and the device.
 *
 * Why tables, and not another design:
 * - A feature needs no new virtual, so the vtable stays fixed and old libraries keep loading.
 * - A table carries `self`, the device instance. The runtime pools devices and tracks the active
 *   one per thread, so only the runtime can hand out the right instance. A function that a
 *   library exports by name has no instance.
 * - A plain C struct has the same layout under every compiler and standard library, and code
 *   written in C can fill or call it. A C++ interface class guarantees neither.
 * - A device that offers no table needs no code.
 *
 * Rules for a table:
 * - It opens with `CatalystDeviceTableHeader`.
 * - Fields are only appended, and each append bumps the table's version. A caller reads a field
 *   only when `header.abi_version` is at least the version that added it.
 * - A field never changes meaning and is never removed. A breaking change is a new table name.
 * - It describes semantics that more than one target can implement. A feature that only one
 *   target needs belongs in that target's own runtime library (`get_runtime_artifacts`), which can
 *   still reach the device's tables through `__catalyst__rt__device_require`.
 *
 * Catalyst adds each table here together with the compiler lowering that calls it.
 */

#pragma once
#ifndef DEVICE_EXTENSIONS_H
#define DEVICE_EXTENSIONS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// The first member of every extension table.
typedef struct {
    /// The version of the table that the device fills, at least 1.
    uint32_t abi_version;
    /// Zero. It names the padding before `self` and keeps room for flags, since the header can
    /// never grow: every table's own fields follow it.
    uint32_t reserved;
    /// The device instance, passed back as the first argument of every function in the table.
    /// Valid for the device's lifetime.
    void *self;
} CatalystDeviceTableHeader;

/// How postselection is applied on a delegated program.
typedef enum {
    /// Project the state and renormalise; fail on zero probability.
    CATALYST_POSTSELECT_FILL_SHOTS = 0,
    /// Keep every shot and mark the ones that fail postselection dead.
    CATALYST_POSTSELECT_HW_LIKE = 1,
} CatalystPostselectMode;

/// Passed as `postselect` when a measurement has no postselection.
#define CATALYST_NO_POSTSELECT (-1)

/**
 * "Delegated": feed-forward handed to the device as data.
 *
 * After `begin_program`, a measurement returns a result handle: a device-owned
 * reference to that measurement's outcome in every shot. Compiled code never
 * reads it as a bit; the device may defer simulation until an output is
 * requested, and may simulate a recorded prefix at any time.
 *
 * Ops between `push_predicate(c)` and the matching `pop_predicate` apply only
 * on shots where every enclosing predicate holds. A measurement under a false
 * predicate does not collapse the state and yields 0. Allocation and release
 * ignore predicates.
 *
 * Version 1: every field below.
 */
typedef struct {
    CatalystDeviceTableHeader header;
    void (*begin_program)(void *self, uint32_t postselect_mode);
    void (*push_predicate)(void *self, bool *condition);
    void (*pop_predicate)(void *self);
    bool *(*result_constant)(void *self, bool value);
    bool *(*result_xor)(void *self, bool *a, bool *b);
    bool *(*result_not)(void *self, bool *a);
    /// `if_true` on shots where `condition` holds, `if_false` on the others.
    bool *(*result_select)(void *self, bool *condition, bool *if_true, bool *if_false);
    /// Compiled code holds `result` no longer.
    void (*release_result)(void *self, bool *result);
    /// Measure the Pauli word, negated if asked. `postselect` is 0, 1 or CATALYST_NO_POSTSELECT.
    /// The runtime calls it for every Pauli measurement while the device is active; before
    /// `begin_program`, it returns a readable bit with the sign applied. May be null: the runtime
    /// then calls `QuantumDevice::PauliMeasure` and applies the sign itself.
    bool *(*pauli_measure)(void *self, const char *word, const intptr_t *wires, size_t num_wires,
                           bool negated, int32_t postselect);
    /// Outcomes of `results` in every shot, bit-packed: shot s is row s of `row_bytes` bytes, and
    /// result i is bit (i % 8) of byte (i / 8). May be null.
    void (*result_samples)(void *self, bool *const *results, size_t num_results, uint8_t *out,
                           size_t num_shots, size_t row_bytes);
} CatalystDelegatedTable;

/// The compiler's verdict on a gadget.
typedef enum {
    /// The compiler did not check the gadget.
    CATALYST_GADGET_UNCHECKED = 0,
    /// The gadget implements its source rotation exactly.
    CATALYST_GADGET_VERIFIED = 1,
    /// The gadget does not implement its source rotation.
    CATALYST_GADGET_MISMATCH = 2,
} CatalystGadgetVerdict;

/**
 * "Gadget": brackets around a span of ops that implements one rotation
 * exp(-i theta/2 P).
 *
 * A bracket informs scheduling, accounting and verification. By default a
 * target runs the span as given. It may substitute its own implementation of
 * the source rotation only after checking the substitute itself, or under an
 * explicit, reported user opt-in. Outcome bits read after the span keep their
 * distribution. Brackets do not nest.
 *
 * Version 1: every field below.
 */
typedef struct {
    CatalystDeviceTableHeader header;
    void (*begin_gadget)(void *self, const char *word, const intptr_t *wires, size_t num_wires,
                         double theta, uint32_t verdict);
    void (*end_gadget)(void *self);
} CatalystGadgetTable;

#ifdef __cplusplus
} // extern "C"

#include <type_traits>

#include "Types.h"
// The tables spell the runtime's `RESULT *` as `bool *` and its `QubitIdType` as `intptr_t`.
static_assert(std::is_same_v<RESULT, bool> && std::is_same_v<QubitIdType, intptr_t>,
              "DeviceExtensions.h spells RESULT and QubitIdType as C types");
#endif

#endif // DEVICE_EXTENSIONS_H
