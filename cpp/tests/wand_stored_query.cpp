// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
// Test-only read-only normalized repository frame-query adapter.
#include <posetrak/db/sync_repository.hpp>

#include <iostream>
#include <memory>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        sqlite3* raw = nullptr;
        if (sqlite3_open_v2(argv[1], &raw, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
            if (raw)
                sqlite3_close(raw);
            throw std::runtime_error("Cannot open stored query fixture read-only");
        }
        std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(raw, sqlite3_close);
        posetrak::SyncConfigRepository repository(db.get());
        auto config = repository.load_policy(argv[2]);
        nlohmann::json queries, results = nlohmann::json::array();
        std::cin >> queries;
        for (auto const& query : queries)
            results.push_back(config.value().clock->time_for_frame(
                query.at("address"), query.value("policy", nlohmann::json::object())));
        std::cout << results.dump();
    } catch (std::exception const& error) {
        std::cerr << error.what();
        return 1;
    }
}
