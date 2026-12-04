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

#include "PeerLink.hpp"

#include "BalboaLink.hpp"
#include "BalboaWire.hpp"
#include "Error.hpp"
#include "HsbLink.hpp"
#include "HsbWire.hpp"
#include "RcLink.hpp"

namespace catalyst::transport::common {

std::unique_ptr<PeerLink> make_coprocessor_link(const std::string &config, const char *backend,
                                                QpShape fwd_shape) {
    const BackendConfig cfg = parse_backend_config(config);
    switch (peer_from_config(config)) {
    case Peer::CATALYST:
        return std::make_unique<RcLink>(cfg.dev, cfg.gid, backend, RcLink::Side::Coprocessor,
                                        frame::geometry_from_config(config), fwd_shape);
    case Peer::HSB:
        return std::make_unique<HsbLink>(cfg.dev, cfg.gid, hsb::ring_from_config(config),
                                         hsb::signal_cuqr_from_config(config));
    case Peer::BALBOA:
        return std::make_unique<BalboaLink>(cfg.dev, cfg.gid, balboa::ring_from_config(config));
    }
    TP_FAIL("%s: unknown peer", backend);
}

} // namespace catalyst::transport::common
