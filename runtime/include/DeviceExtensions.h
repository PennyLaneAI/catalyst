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

#ifdef __cplusplus
} // extern "C"
#endif

#endif // DEVICE_EXTENSIONS_H
