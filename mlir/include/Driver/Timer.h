// Copyright 2024 Xanadu Quantum Technologies Inc.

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

#include <cassert>
#include <chrono>
#include <concepts>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include <iostream>
#include <ratio>
#include <sstream>
#include <string>
#include <string_view>
#include <utility> // std::forward

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/time.h>
#endif

namespace catalyst::utils {

/**
 * @brief std::ratio concept. Ensure the given types have `num` and `den` data for use with time
 * scaling.
 *
 * @tparam T
 */
template <typename T>
concept IsRatio = requires {
    T::num;
    T::den;
    requires std::convertible_to<decltype(T::num), std::intmax_t>;
    requires std::convertible_to<decltype(T::den), std::intmax_t>;
};

/**
 * @brief Utility data-class for POSIX time abstractions with compile-time chosen output. Uses
 * nanosecond-compatible POSIX clocks.
 *
 * @tparam duration std::ratio type to set output scale, matching std::chrono constants.
 */
template <IsRatio Duration = std::milli> class CPUTimeInstance {
  public:
    CPUTimeInstance() : t{} {}

    /**
     * @brief Return an fixed integer type casting of time values at the chosen precision.
     *
     * @return int64_t
     */
    double getTime() {
#ifdef _WIN32
        // Kernel plus user time of the process, in units of 100 ns.
        FILETIME creation, exit, kernel, user;
        if (GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) {
            ULARGE_INTEGER k, u;
            k.LowPart = kernel.dwLowDateTime;
            k.HighPart = kernel.dwHighDateTime;
            u.LowPart = user.dwLowDateTime;
            u.HighPart = user.dwHighDateTime;
            const ULONGLONG ticks = k.QuadPart + u.QuadPart;
            t.tv_sec = static_cast<time_t>(ticks / 10'000'000);
            t.tv_nsec = static_cast<long>(ticks % 10'000'000 * 100);
            return static_cast<double>(t.tv_sec * Duration::den + t.tv_nsec);
        }
        return 0.0;
#else
        if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) == 0) {
            return static_cast<double>(t.tv_sec * Duration::den + t.tv_nsec);
        }
        return 0.0;
#endif
    }

  private:
    timespec t;
};

/// Width of the stage-name column in the diagnostics console output.
inline constexpr int DIAGNOSTICS_NAME_WIDTH = 32;
/// Width of the walltime and cputime value columns in the diagnostics console output.
inline constexpr int DIAGNOSTICS_VALUE_WIDTH = 12;

/// Format a duration in milliseconds as "<value> ms" with three decimals.
inline std::string formatMilliseconds(double milliseconds) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(3) << milliseconds << " ms";
    return stream.str();
}

template <IsRatio Duration = std::milli> static inline double getClock() {
    CPUTimeInstance<std::nano> t;
    return t.getTime() * (static_cast<double>(Duration::den) / std::nano::den);
}

/**
 * Timer: A template-header utility class to measure the wall-time and CPU-time of code blocks.
 *
 * To display results, run the driver with the `ENABLE_DIAGNOSTICS=ON` variable.
 * To store results in YAML format, use `DIAGNOSTICS_RESULTS_PATH=/path/to/file.yml`
 * along with `ENABLE_DIAGNOSTICS=ON`.
 */
template <IsRatio Duration = std::milli> class Timer {
  private:
    // Toggle the support w.r.t. the value of `ENABLE_DIAGNOSTICS`
    bool debug_timer;

    // Manage the call order of `start` and `stop` methods
    bool running;

    // Start and stop time points using high_resolution_clock
    std::chrono::time_point<std::chrono::high_resolution_clock> start_wall_time_;
    std::chrono::time_point<std::chrono::high_resolution_clock> stop_wall_time_;

    // Start and stop CPU Time using the system clock
    double start_cpu_time_;
    double stop_cpu_time_;

    static inline bool enable_debug_timer() noexcept {
        char *value = getenv("ENABLE_DIAGNOSTICS");
        return value && std::string(value) == "ON";
    }

  public:
    explicit Timer() : debug_timer(enable_debug_timer()), running(false) {}

    [[nodiscard]] bool is_active() const noexcept { return running; }

    void start() noexcept {
        if (debug_timer) {
            start_wall_time_ = std::chrono::high_resolution_clock::now();
            start_cpu_time_ = getClock<Duration>();
            running = true;
        }
    }

    void stop() noexcept {
        if (debug_timer && running) {
            stop_cpu_time_ = getClock<Duration>();
            stop_wall_time_ = std::chrono::high_resolution_clock::now();
            running = false;
        }
    }

    [[nodiscard]] auto elapsed() noexcept {
        if (debug_timer) {
            if (running) {
                stop();
            }
            return std::chrono::duration_cast<std::chrono::nanoseconds>(stop_wall_time_ -
                                                                        start_wall_time_);
        } else {
            return std::chrono::nanoseconds(0);
        }
    }

    void print(const std::string &name, bool add_endl = true) noexcept {
        // Convert nanoseconds (long) to milliseconds (double)
        const auto wall_elapsed = static_cast<double>(elapsed().count()) / 1e6;
        // getClock() already returns the CPU time in Duration units.
        const auto cpu_elapsed = stop_cpu_time_ - start_cpu_time_;

        // Same column widths as the frontend's console output (catalyst/debug/instruments.py), so
        // that the lines of both line up.
        std::cerr << "[DIAGNOSTICS] Running " << std::setw(DIAGNOSTICS_NAME_WIDTH) << std::left
                  << name;
        std::cerr << "\t" << "walltime: " << std::setw(DIAGNOSTICS_VALUE_WIDTH) << std::left
                  << formatMilliseconds(wall_elapsed);
        std::cerr << "\t" << "cputime: " << std::setw(DIAGNOSTICS_VALUE_WIDTH) << std::left
                  << formatMilliseconds(cpu_elapsed);
        if (add_endl) {
            std::cerr << "\n";
        }
    }

    void store(const std::string &name, const std::filesystem::path &file_path) {
        // Convert nanoseconds (long) to milliseconds (double)
        const auto wall_elapsed = static_cast<double>(elapsed().count()) / 1e6;
        // getClock() already returns the CPU time in Duration units.
        const auto cpu_elapsed = stop_cpu_time_ - start_cpu_time_;

        const std::string_view key_padding = "          ";
        const std::string_view val_padding = "              ";

        if (!std::filesystem::exists(file_path)) {
            std::ofstream ofile(file_path);
            assert(ofile.is_open() && "Invalid file to store timer results");
            ofile << key_padding << "- " << name << ":\n";
            ofile << val_padding << "walltime: " << wall_elapsed << "\n";
            ofile << val_padding << "cputime: " << cpu_elapsed << "\n";
            ofile.close();
            return;
        }

        // Second, update the file
        std::ofstream ofile(file_path, std::ios::app);
        assert(ofile.is_open() && "Invalid file to store timer results");
        ofile << key_padding << "- " << name << ":\n";
        ofile << val_padding << "walltime: " << wall_elapsed << "\n";
        ofile << val_padding << "cputime: " << cpu_elapsed << "\n";
        ofile.close();
    }

    void dump(const std::string &name, bool add_endl = true) {
        if (!debug_timer) {
            return;
        }

        char *file = getenv("DIAGNOSTICS_RESULTS_PATH");
        if (!file) {
            print(name, add_endl);
            return;
        }
        // else
        store(name, std::filesystem::path{file});
    }

    template <typename Function, typename... Args>
        requires std::is_invocable_v<Function, Args...>
    static auto timer(Function func, const std::string &name, bool add_endl, Args &&...args) {
        if (!enable_debug_timer()) {
            return func(std::forward<Args>(args)...);
        }

        Timer<Duration> timer{};

        timer.start();
        auto result = func(std::forward<Args>(args)...);
        timer.dump(name, add_endl);

        return result;
    }
};
} // namespace catalyst::utils
