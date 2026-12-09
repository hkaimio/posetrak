// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/sync_job.hpp>
namespace posetrak {
namespace {
ProducerBindingData parse_binding(ProducerBindingData value) {
    auto wire = nlohmann::json::parse(value.verification, nullptr, false);
    value.verification_source.reset();
    value.verification_method.reset();
    if (wire.is_object()) {
        for (auto const& pair : {std::pair{"source_sha256", &value.verification_source},
                                 std::pair{"validation_method", &value.verification_method}})
            if (wire.contains(pair.first) && wire[pair.first].is_string())
                *pair.second = wire[pair.first].get<std::string>();
    }
    return value;
}
}  // namespace
ProducerBinding::ProducerBinding(ProducerBindingData value)
    : SyncValue(parse_binding(std::move(value))) {}
}  // namespace posetrak
