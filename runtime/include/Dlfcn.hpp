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

// <dlfcn.h> on POSIX. On Windows, the part of it that the runtime uses, on top of LoadLibraryExW.

#pragma once

#ifndef _WIN32
#include <dlfcn.h>
#else

#include <filesystem>
#include <string>
#include <string_view>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// Windows binds symbols at load time and has no global symbol namespace, so only RTLD_NODELETE
// has an effect: it pins the module.
#define RTLD_LAZY 0x1
#define RTLD_NOW 0x2
#define RTLD_GLOBAL 0x100
#define RTLD_LOCAL 0x0
#define RTLD_NODELETE 0x1000

namespace Catalyst::Runtime::Dlfcn {

struct Error {
    std::string message;
    bool pending = false;
};

inline Error &lastError() {
    thread_local Error error;
    return error;
}

inline void setError(const std::string &context) {
    const DWORD code = GetLastError();
    std::string message = context + ": Windows error " + std::to_string(code);

    wchar_t *text = nullptr;
    const DWORD length = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, 0, reinterpret_cast<LPWSTR>(&text), 0, nullptr);
    if (length > 0) {
        // Messages reach Python as UTF-8.
        const int size = WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(length), nullptr, 0,
                                             nullptr, nullptr);
        std::string utf8(static_cast<size_t>(size), '\0');
        WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(length), utf8.data(), size, nullptr,
                            nullptr);
        while (!utf8.empty() && (utf8.back() == '\n' || utf8.back() == '\r')) {
            utf8.pop_back();
        }
        message += ", " + utf8;
    }
    LocalFree(text);

    lastError() = {std::move(message), true};
}

} // namespace Catalyst::Runtime::Dlfcn

// `filename` is UTF-8.
inline void *dlopen(const char *filename, int flags) {
    const std::string_view name(filename);
    std::filesystem::path path(std::u8string(name.begin(), name.end()));

    DWORD search = LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    if (path.has_parent_path()) {
        // Search the library's own directory for its dependencies, as the $ORIGIN RPATH of
        // Catalyst's libraries does elsewhere. This flag needs an absolute path.
        std::error_code ec;
        path = std::filesystem::absolute(path, ec);
        search |= LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
    }

    HMODULE module = LoadLibraryExW(path.c_str(), nullptr, search);
    if (!module) {
        Catalyst::Runtime::Dlfcn::setError("LoadLibrary failed for " + std::string(name));
        return nullptr;
    }
    if (flags & RTLD_NODELETE) {
        HMODULE pinned = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           reinterpret_cast<LPCWSTR>(module), &pinned);
    }
    return module;
}

inline void *dlsym(void *handle, const char *symbol) {
    FARPROC address = GetProcAddress(static_cast<HMODULE>(handle), symbol);
    if (!address) {
        Catalyst::Runtime::Dlfcn::setError("GetProcAddress failed for " + std::string(symbol));
        return nullptr;
    }
    return reinterpret_cast<void *>(address);
}

inline int dlclose(void *handle) {
    if (!FreeLibrary(static_cast<HMODULE>(handle))) {
        Catalyst::Runtime::Dlfcn::setError("FreeLibrary failed");
        return -1;
    }
    return 0;
}

inline char *dlerror() {
    auto &error = Catalyst::Runtime::Dlfcn::lastError();
    if (!error.pending) {
        return nullptr;
    }
    error.pending = false;
    return error.message.data();
}

#endif // _WIN32
