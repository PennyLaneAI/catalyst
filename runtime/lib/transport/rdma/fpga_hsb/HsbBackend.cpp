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

// HsbBackend.cpp - the plugin entry point for the VPK120 controller behind HSB (hwhs-hsb).
//
// Config keys, all optional:
//   frame=bl16|cuqr     the frames requests and replies travel in (default bl16), with
//   frame_payload=<n>   the largest payload either way (CUQR: at most 40 B)
//   reply_to_us=<n>     the engine gives up on a reply after this long (default 1 s)
//   pacer=off|hw        hw: the PL pacer issues every round (HsbControllerSession.hpp)
//   pacer_freq, pacer_cnt, pacer_depth, pacer_span, pacer_seed, pacer_trace, pacer_trace_out,
//   pacer_table         as the hwhs backend's keys of the same name
//   stream=0|1          1: run_paced() streams HSB's data_gen instead (StreamCfg)
//   stream_seconds=<s>  run_paced() stops the stream after this long; 0 (default): it returns at
//                       once and the stream runs until stop()
//   stream_gbps=<g>     what the source offers (default 0: as fast as it goes)
//   stream_pages=<n>    128 B pages per packet (default 8)
//   stream_pattern=counter|prbs
//                       what data_gen sends: a 16-bit counter (default) or PRBS values

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ConfigParser.hpp"
#include "Frame.hpp"
#include "HsbControllerSession.hpp"
#include "TransportBackend.h"

namespace {

namespace cp = catalyst::transport::common::configparser;

// `key` as an unsigned integer (decimal or 0x hex), `dflt` when absent.
std::uint64_t number(const std::string &config, const char *key, std::uint64_t dflt) {
    const auto v = cp::find(config, key);
    return v ? cp::parse_u64(*v, key) : dflt;
}

// `key` as a real number, `dflt` when absent.
double real(const std::string &config, const char *key, double dflt) {
    const auto v = cp::find(config, key);
    if (!v) {
        return dflt;
    }
    const std::string text{*v};
    char *end = nullptr;
    const double d = std::strtod(text.c_str(), &end);
    if (text.empty() || *end != '\0') {
        throw std::runtime_error(std::string(key) + ": '" + text + "' is not a number");
    }
    return d;
}

catalyst::transport::ControllerSession *make_hsb_controller(const std::string &config) {
    const std::string pacer_mode{cp::find(config, "pacer").value_or("off")};
    if (pacer_mode != "off" && pacer_mode != "hw") {
        throw std::runtime_error("unknown pacer '" + pacer_mode + "' (want off|hw)");
    }
    catalyst::transport::hsb::PacerCfg pacer;
    pacer.enable = pacer_mode == "hw";
    pacer.freq = number(config, "pacer_freq", 0);
    pacer.cnt = static_cast<std::uint32_t>(number(config, "pacer_cnt", 1));
    pacer.depth = static_cast<std::uint32_t>(number(config, "pacer_depth", 256));
    pacer.span = static_cast<std::uint32_t>(number(config, "pacer_span", 0));
    pacer.seed = static_cast<std::uint32_t>(number(config, "pacer_seed", 0));
    // The trace RAM is fixed on this board, so pacer_trace can only confirm where it is.
    if (number(config, "pacer_trace", HWHS_PHYS_TRACE) != HWHS_PHYS_TRACE) {
        throw std::runtime_error("pacer_trace: the trace RAM is at 0x92000000 on this board");
    }
    pacer.trace_out = std::string{cp::find(config, "pacer_trace_out").value_or("")};
    pacer.table_path = std::string{cp::find(config, "pacer_table").value_or("")};

    catalyst::transport::hsb::StreamCfg stream;
    stream.enable = number(config, "stream", 0) != 0;
    stream.seconds = real(config, "stream_seconds", 0.0);
    stream.gbps = real(config, "stream_gbps", 0.0);
    stream.pages = static_cast<std::uint32_t>(number(config, "stream_pages", 8));
    const std::string pattern{cp::find(config, "stream_pattern").value_or("counter")};
    if (pattern != "counter" && pattern != "prbs") {
        throw std::runtime_error("unknown stream_pattern '" + pattern + "' (want counter|prbs)");
    }
    stream.prbs = pattern == "prbs";

    const auto mode = catalyst::transport::common::frame::geometry_from_config(config).mode;
    return new catalyst::transport::hsb::HsbControllerSession(
        number(config, "reply_to_us", 1'000'000), pacer, mode,
        number(config, "frame_payload", catalyst::transport::common::PAYLOAD_DATA_BYTES), stream);
}

} // namespace

GENERATE_TRANSPORT_CONTROLLER_FACTORY(CatalystTransportController, make_hsb_controller)
CATALYST_TRANSPORT_BACKEND_CAPS("hsb_hwhs", CATALYST_TRANSPORT_ROLE_BIT_CONTROLLER,
                                CATALYST_TRANSPORT_MEM_BIT(CpuRam) |
                                    CATALYST_TRANSPORT_MEM_BIT(Other),
                                CATALYST_TRANSPORT_FRAME_BL16 | CATALYST_TRANSPORT_FRAME_CUQR, 0,
                                40, 40, 1)
