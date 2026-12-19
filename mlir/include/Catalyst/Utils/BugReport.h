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

#pragma once

#include "llvm/Support/PrettyStackTrace.h"
#include "llvm/Support/raw_ostream.h"

namespace catalyst {

inline void configureBugReportMsg() {
    // LLVM retains the pointer, so both messages must have static storage.
    llvm::setBugReportMsg(
        llvm::errs().has_colors()
            ? "\033[1;31mPLEASE submit a bug report to "
              "\033[1;33mhttps://github.com/PennyLaneAI/catalyst/issues/"
              "\033[1;31m and include the crash backtrace and instructions to reproduce the bug."
              "\033[0m\n"
            : "PLEASE submit a bug report to https://github.com/PennyLaneAI/catalyst/issues/ "
              "and include the crash backtrace and instructions to reproduce the bug.\n");
}

} // namespace catalyst
