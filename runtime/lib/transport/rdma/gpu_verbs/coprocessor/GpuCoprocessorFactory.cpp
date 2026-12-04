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
 * Plugin entry point for the GPU-verbs coprocessor backend. A loader dlopen's
 * this .so and resolves CatalystTransportCoprocessorFactory.
 * The coprocessor function is bound after construction via
 * set_coprocessor_launcher(): a launch-once function invoked at start() to
 * launch the on-device decode kernel (the kernel itself lives in
 * GpuLaunchers.hip); nullptr selects the built-in echo launcher. This backend
 * supports only the launcher convention; binding a per-message function via
 * set_coprocessor_fn throws (the base class default), so a mis-bind fails at
 * bind time rather than hanging at run time.
 */

#include <string>

#include "BackendConfig.hpp"
#include "GpuCoprocessorSession.hpp"
#include "PeerLink.hpp"
#include "TransportBackend.h"

namespace {
catalyst::transport::CoprocessorSession *make_gpu_coprocessor(const std::string &config) {
    namespace common = catalyst::transport::common;
    namespace gpu_verbs = catalyst::transport::gpu_verbs;
    // `gpu` is optional and defaults to device 0
    const int gpu_device = common::configparser::parse_optional_index(config, "gpu", 0);
    const int cpu = common::configparser::parse_optional_index(config, "cpu_pin", -1);
    const bool rt = common::configparser::parse_optional_index(config, "rt", 0) != 0;
    // The host thread relays each CUQR arrival from HSB to the kernel, from the immediate's
    // completion. The config's own hsb_imm comes later, so it wins.
    auto *session = new gpu_verbs::GpuCoprocessorSession(
        gpu_device, common::make_coprocessor_link("hsb_imm=1;" + config, "gpu_verbs",
                                                  gpu_verbs::GpuCoprocessorSession::FWD_QP_SHAPE));
    session->set_thread_affinity(cpu, rt);
    session->set_device_send(common::configparser::parse_optional_index(config, "gpu_send", 1) !=
                             0);
    return session;
}
} // namespace

GENERATE_TRANSPORT_COPROCESSOR_FACTORY(CatalystTransportCoprocessor, make_gpu_coprocessor)
CATALYST_TRANSPORT_BACKEND_CAPS("gpu_verbs", CATALYST_TRANSPORT_ROLE_BIT_COPROCESSOR,
                                CATALYST_TRANSPORT_MEM_BIT(GpuHbm),
                                CATALYST_TRANSPORT_FRAME_BL16 | CATALYST_TRANSPORT_FRAME_BLV |
                                    CATALYST_TRANSPORT_FRAME_CUQR,
                                CATALYST_TRANSPORT_CONV_BIT(LaunchOnce), UINT32_MAX, UINT32_MAX, 1)
