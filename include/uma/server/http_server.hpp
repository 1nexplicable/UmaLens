#pragma once

#include "uma/core/database.hpp"
#include "uma/core/scenario_concept.hpp"
#include "uma/nn/evaluator.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace uma {

enum class PerformanceProfile : uint8_t {
    Auto = 0,
    High = 1,
    Balanced = 2
};

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 18765;
    std::string profile = "auto";  // auto | high | balanced
    std::size_t max_body_bytes = 2 * 1024 * 1024;  // 2 MB
    int max_connections = 64;
    std::shared_ptr<const IUafEvaluator> uaf_high_eval;
    std::shared_ptr<const IUafEvaluator> uaf_balanced_eval;
    std::shared_ptr<const IUafEvaluator> larc_high_eval;
    std::shared_ptr<const IUafEvaluator> larc_balanced_eval;
};

struct HttpRequest {
    std::string method;
    std::string target;  // Raw request-target (e.g. /api/v1/health?foo=1)
    std::string path;    // Path without query string
    std::map<std::string, std::string> headers;  // Lower-cased header names
    std::string body;
};

struct HttpResponse {
    int status_code = 200;
    std::string status_text = "OK";
    std::map<std::string, std::string> headers;
    std::string body;
};

struct WsFrame {
    bool fin = true;
    uint8_t opcode = 0x1;
    bool masked = false;
    std::array<uint8_t, 4> mask_key{};
    std::string payload;
};

enum class WsParseStatus : uint8_t {
    Ok = 0,
    Incomplete = 1,
    Error = 2
};

// Performance profile helpers
bool parse_performance_profile(std::string_view name, PerformanceProfile& out) noexcept;
std::string_view profile_to_string(PerformanceProfile p) noexcept;
PerformanceProfile resolve_performance_profile(
    PerformanceProfile requested,
    unsigned int hardware_threads,
    bool has_dml_gpu) noexcept;
PerformanceProfile resolve_performance_profile(PerformanceProfile requested, unsigned int hardware_threads) noexcept;
int compute_worker_threads(PerformanceProfile resolved, unsigned int hardware_threads) noexcept;

// RFC 6455 WebSocket helpers
std::string sha1_raw(std::string_view input);
std::string base64_encode(const uint8_t* data, std::size_t len);
std::string compute_websocket_accept(std::string_view client_key);

std::vector<uint8_t> encode_websocket_frame(
    uint8_t opcode,
    std::string_view payload,
    bool mask = false,
    uint32_t mask_key = 0x12345678u);

WsParseStatus decode_websocket_frame(
    const uint8_t* data,
    std::size_t len,
    WsFrame& out_frame,
    std::size_t& out_bytes_consumed,
    std::size_t max_payload_bytes = 2 * 1024 * 1024);

class HttpServer {
public:
    HttpServer(const GameDatabase& db, const EngineRegistry& registry, HttpServerConfig config = {});
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Starts listening and spawns the accept thread. Returns false on socket/bind/listen failure.
    bool start(std::string* error_msg = nullptr);

    // Gracefully closes sockets and joins all server threads.
    void stop();

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint16_t bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
    const std::string& host() const noexcept { return config_.host; }
    std::string active_profile_name() const;
    int worker_threads() const noexcept { return worker_threads_; }
    unsigned int hardware_threads() const noexcept { return hardware_threads_; }

    // Pure HTTP request router (also directly testable without sockets)
    HttpResponse handle_http_request(const HttpRequest& req) const;

    // Builds /api/v1/health JSON payload
    nlohmann::json build_health_json() const;

private:
    struct ClientSlot;

    struct PreparedInfer {
        int status_code = 200;
        std::string error_msg;
        std::string scenario;
        std::string active_profile;
        nlohmann::json patched_request;
    };

    PreparedInfer prepare_infer_request(const nlohmann::json& raw_req, bool is_event) const;
    nlohmann::json execute_prepared_infer(const PreparedInfer& prep, bool is_event, int& out_status) const;
    PerformanceProfile resolve_effective_profile(PerformanceProfile requested) const noexcept;

    void accept_loop();
    void handle_client(std::uintptr_t sock_handle);
    void handle_websocket_session(std::uintptr_t sock_handle, std::string& rx_buf);
    void reap_finished_clients_locked();

    const GameDatabase& db_;
    const EngineRegistry& registry_;
    HttpServerConfig config_;
    HardwareProbeInfo hw_info_{};
    unsigned int hardware_threads_ = 1;
    PerformanceProfile resolved_profile_ = PerformanceProfile::Balanced;
    int worker_threads_ = 2;
    bool wsa_initialized_ = false;

    std::atomic<bool> running_{false};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<std::uintptr_t> listen_sock_{static_cast<std::uintptr_t>(~0ULL)};

    std::thread accept_thread_;
    mutable std::mutex clients_mutex_;
    std::vector<std::unique_ptr<ClientSlot>> clients_;
};

}  // namespace uma
