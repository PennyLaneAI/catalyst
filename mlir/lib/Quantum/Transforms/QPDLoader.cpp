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

#include "Quantum/Transforms/QPDLoader.h"

#include <atomic>
#include <string>

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

namespace catalyst::quantum {

// TODO: genericize this
PythonRuleLoweringFn pythonRuleLowering = nullptr;

#ifndef _WIN32
namespace {

// Cache the resolution attempt so
// repeated calls don't keep paying
// the symbol lookup cost.
std::atomic<bool> resolutionAttempted{false};

static const std::string pluginName = "libQuantumPythonDecompositions.so";

// Resolve the plugin path. Search order:
// 1. $CATALYST_QPD (explicit override).
// 2. function parameter
// 3. <exe_dir>/../lib/libQuantumPythonDecompositions.so (build & install)
// 4. <exe_dir>/libQuantumPythonDecompositions.so (alongside)
std::string resolvePluginPath(std::string libQPDPath) {
    if (auto override_ = llvm::sys::Process::GetEnv("CATALYST_QPD")) {
        return *override_;
    }

    auto checkCandidate = [](llvm::SmallString<256> &path) -> std::string {
        if (!llvm::sys::fs::exists(path)) {
            return {};
        }

        if (llvm::sys::fs::is_directory(path)) {
            llvm::SmallString<256> candidate(path);
            llvm::sys::path::append(candidate, pluginName);
            if (llvm::sys::fs::exists(candidate)) {
                return std::string(candidate);
            }
            return {};
        }
        return std::string(path);
    };

    llvm::SmallString<256> inputPath(libQPDPath);
    std::string result = checkCandidate(inputPath);
    if (!result.empty()) {
        LDBG(2) << "Found libQuantumPythonDecompositions path from function parameter:" << result
                << "\n";
        return result;
    }

    std::string exe = llvm::sys::fs::getMainExecutable(nullptr, nullptr);
    if (exe.empty()) {
        return {};
    }
    llvm::SmallString<256> exeDir(exe);
    llvm::sys::path::remove_filename(exeDir);

    for (llvm::StringRef rel : {"../lib", "."}) {
        llvm::SmallString<256> base(exeDir);
        llvm::sys::path::append(base, rel);
        result = checkCandidate(base);
        if (!result.empty()) {
            return result;
        }
    }
    return {};
}

// Ensure libpython is loaded into the process before the plugin .so is opened.
bool tryLoadLibpython(llvm::StringRef where) {
    if (where.empty()) {
        return false;
    }

    auto h = ::dlopen(where.str().c_str(), RTLD_GLOBAL | RTLD_LAZY);
    if (!h) {
        llvm::errs() << "[QPD-loader] libpython dlopen failed: " << ::dlerror() << "\n";
        return false;
    }
    LDBG() << "[QPD-loader] libpython loaded from: " << where << "\n";
    return true;
}

// Try, in order:
//   1. $CATALYST_LIBPYTHON: explicit user override (any deployment)
//   2. function parameter
void ensureLibpythonLoaded(std::string libpythonPath) {
    if (auto over = llvm::sys::Process::GetEnv("CATALYST_LIBPYTHON")) {
        if (tryLoadLibpython(*over)) {
            LDBG() << "Found python from CATALYST_LIBPYTHON environment variable:" << over;
        }
        return;
    }

    if (tryLoadLibpython(libpythonPath)) {
        LDBG() << "Found python from input path: " << libpythonPath;
        return;
    }

    llvm::errs() << "[QPD-loader] libpython could not be resolved, the plugin will likely fail "
                    "with undefined symbols.\n"
                    "Set the `CATALYST_LIBPYTHON` environment variable to your libpython shared "
                    "library path to prevent this.\n";
}

PythonRuleLoweringFn loadAndResolve(std::string libQPDPath, std::string libpythonPath) {
    std::string path = resolvePluginPath(libQPDPath);
    if (path.empty()) {
        llvm::errs() << "[QPD-loader] The plugin path could not be resolved.\n";
        return nullptr;
    }
    LDBG() << "[QPD-loader] plugin resolved at: " << path << "\n";

    ensureLibpythonLoaded(libpythonPath);

    // Open with RTLD_GLOBAL so nanobind's internals map to Python's runtime
    // memory space
    void *libHandle = ::dlopen(path.c_str(), RTLD_GLOBAL | RTLD_LAZY);
    if (!libHandle) {
        llvm::errs() << "[QPD-loader] dlopen('" << path << "') failed: " << ::dlerror() << "\n";
        return nullptr;
    }

    // use a c-safe function for getting the lowering function to allow cpp types in the python
    // caller
    auto *getLoweringFunction =
        reinterpret_cast<void *(*)()>(::dlsym(libHandle, "getPythonRuleLoweringFunction"));
    if (!getLoweringFunction) {
        llvm::errs() << "[QPD-loader] dlopen succeeded but symbol "
                        "'getPythonRuleLoweringFunction' not found in '"
                     << path << "'\n";
        return nullptr;
    }

    // resolve the proper python-decomposition lowering function via the getter
    auto *sym = reinterpret_cast<PythonRuleLoweringFn>(getLoweringFunction());
    if (!sym) {
        llvm::errs() << "[QPD-loader] dlopen succeeded but symbol "
                        "'pythonRuleLoweringFunction' not found in '"
                     << path << "'\n";
    }
    return sym;
}

} // namespace
#endif

bool loadQPD(std::string libQPDPath, std::string libpythonPath) {
#ifdef _WIN32
    // The plugin resolves MLIR symbols from the process that loads it, which a Windows DLL cannot
    // do.
    llvm::errs()
        << "[QPD-loader] On-demand decomposition rules are not supported on Windows yet.\n";
    return false;
#else
    if (pythonRuleLowering) {
        return true;
    }

    // Avoid additional lookups
    if (resolutionAttempted.exchange(true)) {
        // explicit check in case of thread race conditions
        return pythonRuleLowering != nullptr;
    }

    pythonRuleLowering = loadAndResolve(libQPDPath, libpythonPath);

    return pythonRuleLowering != nullptr;
#endif
}

} // namespace catalyst::quantum
