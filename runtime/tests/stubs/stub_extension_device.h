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

// The extension table that StubExtensionDevice offers, shared by the stub library and the tests,
// as a real table is shared by a device and its callers through DeviceExtensions.h.

#pragma once

#include <stdint.h>

#include "DeviceExtensions.h"

/// The value `answer` returns: the device instance's own field, reached through `self`.
#define STUB_EXTENSION_ANSWER 42

/// "Stub", version 1.
typedef struct {
    CatalystDeviceTableHeader header;
    int32_t (*answer)(void *self);
} StubExtensionTable;
