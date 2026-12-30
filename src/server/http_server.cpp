#include "uma/server/http_server.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstring>
#include <sstream>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace uma {

namespace {

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidSock = INVALID_SOCKET;

inline std::uintptr_t to_handle(NativeSocket s) noexcept {
    return static_cast<std::uintptr_t>(s);
}
inline NativeSocket from_handle(std::uintptr_t h) noexcept {
    return static_cast<NativeSocket>(h);
}
inline void close_native_socket(NativeSocket s) noexcept {
    if (s != INVALID_SOCKET) {
        ::closesocket(s);
    }
}
inline void shutdown_native_socket(NativeSocket s) noexcept {
    if (s != INVALID_SOCKET) {
        ::shutdown(s, SD_BOTH);
    }
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidSock = -1;

inline std::uintptr_t to_handle(NativeSocket s) noexcept {
    return static_cast<std::uintptr_t>(static_cast<std::intptr_t>(s));
}
inline NativeSocket from_handle(std::uintptr_t h) noexcept {
    return static_cast<NativeSocket>(static_cast<std::intptr_t>(h));
}
inline void close_native_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::close(s);
    }
}
inline void shutdown_native_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::shutdown(s, SHUT_RDWR);
    }
}
#endif

const std::uintptr_t kInvalidHandle = to_handle(kInvalidSock);
constexpr std::string_view kWsMagicGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
constexpr std::size_t kMaxHeaderBytes = 64 * 1024;

inline uint32_t rotl32(uint32_t x, unsigned int n) noexcept {
    return (x << n) | (x >> (32u - n));
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char ch : s) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

std::string_view trim_ows(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

bool header_contains_token(const std::map<std::string, std::string>& headers, const char* key, std::string_view token_lower) {
    auto it = headers.find(key);
    if (it == headers.end()) return false;
    const std::string lower = to_lower_ascii(it->second);
    std::size_t start = 0;
    while (start < lower.size()) {
        std::size_t comma = lower.find(',', start);
        if (comma == std::string::npos) comma = lower.size();
        const std::string_view part = trim_ows(std::string_view(lower).substr(start, comma - start));
        if (part == token_lower) return true;
        start = comma + 1;
    }
    return false;
}

bool parse_strict_size(std::string_view s, std::size_t& out) noexcept {
    s = trim_ows(s);
    if (s.empty()) return false;
    std::size_t val = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = val;
    return true;
}

const char* http_status_reason(int code) noexcept {
    switch (code) {
        case 101: return "Switching Protocols";
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default:  return "OK";
    }
}

void add_cors_headers(HttpResponse& resp) {
    resp.headers["Access-Control-Allow-Origin"] = "*";
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS";
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With";
}

HttpResponse make_json_response(int code, const nlohmann::json& payload) {
    HttpResponse resp;
    resp.status_code = code;
    resp.status_text = http_status_reason(code);
    resp.headers["Content-Type"] = "application/json; charset=utf-8";
    add_cors_headers(resp);
    resp.body = payload.dump();
    return resp;
}

std::string serialize_http_response(const HttpResponse& resp) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << resp.status_code << " " << resp.status_text << "\r\n";
    for (const auto& [k, v] : resp.headers) {
        oss << k << ": " << v << "\r\n";
    }
    if (resp.headers.find("Content-Length") == resp.headers.end() && resp.status_code != 101) {
        oss << "Content-Length: " << resp.body.size() << "\r\n";
    }
    oss << "\r\n";
    std::string out = oss.str();
    out.append(resp.body);
    return out;
}

bool send_all(NativeSocket sock, const uint8_t* data, std::size_t len) noexcept {
    std::size_t sent_total = 0;
    while (sent_total < len) {
        const std::size_t rem = len - sent_total;
#ifdef _WIN32
        const int chunk = static_cast<int>(std::min<std::size_t>(rem, 65536));
        const int n = ::send(sock, reinterpret_cast<const char*>(data + sent_total), chunk, 0);
#else
        const ssize_t n = ::send(sock, data + sent_total, rem, 0);
#endif
        if (n <= 0) return false;
        sent_total += static_cast<std::size_t>(n);
    }
    return true;
}

bool send_all_str(NativeSocket sock, std::string_view s) noexcept {
    return send_all(sock, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

// Waits up to timeout_ms for readability; returns 1 if readable, 0 on timeout, -1 on error.
int wait_readable(NativeSocket sock, int timeout_ms) noexcept {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(sock, &rfds);
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
#ifdef _WIN32
    return ::select(0, &rfds, nullptr, nullptr, &tv);
#else
    return ::select(sock + 1, &rfds, nullptr, nullptr, &tv);
#endif
}

// Reads some bytes into rx_buf while respecting running_. Returns >0 bytes read, 0 on EOF/stop, -1 on error.
int recv_chunk_interruptible(NativeSocket sock, std::string& rx_buf, const std::atomic<bool>& running) {
    char buf[8192];
    while (running.load(std::memory_order_acquire)) {
        const int ready = wait_readable(sock, 150);
        if (ready == 0) continue;
        if (ready < 0) return -1;
        const int n = ::recv(sock, buf, static_cast<int>(sizeof(buf)), 0);
        if (n > 0) {
            rx_buf.append(buf, static_cast<std::size_t>(n));
            return n;
        }
        if (n == 0) return 0;
        return -1;
    }
    return 0;
}

bool parse_http_header_block(std::string_view block, HttpRequest& out_req) {
    const std::size_t first_crlf = block.find("\r\n");
    const std::string_view req_line = (first_crlf == std::string_view::npos) ? block : block.substr(0, first_crlf);

    const std::size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) return false;
    const std::size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos || sp2 <= sp1 + 1) return false;

    out_req.method = std::string(req_line.substr(0, sp1));
    out_req.target = std::string(req_line.substr(sp1 + 1, sp2 - (sp1 + 1)));
    const std::string_view version = trim_ows(req_line.substr(sp2 + 1));
    if (version.rfind("HTTP/", 0) != 0) return false;

    const std::size_t qpos = out_req.target.find('?');
    out_req.path = (qpos == std::string::npos) ? out_req.target : out_req.target.substr(0, qpos);

    out_req.headers.clear();
    if (first_crlf == std::string_view::npos) return true;

    std::size_t pos = first_crlf + 2;
    while (pos < block.size()) {
        std::size_t next = block.find("\r\n", pos);
        if (next == std::string_view::npos) next = block.size();
        const std::string_view line = block.substr(pos, next - pos);
        if (!line.empty()) {
            const std::size_t colon = line.find(':');
            if (colon == std::string_view::npos) return false;
            const std::string key = to_lower_ascii(trim_ows(line.substr(0, colon)));
            const std::string val = std::string(trim_ows(line.substr(colon + 1)));
            out_req.headers[key] = val;
        }
        pos = next + 2;
    }
    return true;
}

// Reads chunked HTTP body incrementally, enforcing max_body_bytes.
// Returns 1 on success, 0 on incomplete/EOF, -1 on syntax error, -2 on payload too large.
int read_chunked_body(
    NativeSocket sock,
    std::string& rx_buf,
    const std::atomic<bool>& running,
    std::size_t max_body_bytes,
    std::string& out_body) {
    out_body.clear();
    while (true) {
        std::size_t line_end = rx_buf.find("\r\n");
        while (line_end == std::string::npos) {
            if (rx_buf.size() > 4096) return -1;
            const int r = recv_chunk_interruptible(sock, rx_buf, running);
            if (r <= 0) return 0;
            line_end = rx_buf.find("\r\n");
        }
        std::string_view size_line(rx_buf.data(), line_end);
        const std::size_t semi = size_line.find(';');
        if (semi != std::string_view::npos) size_line = size_line.substr(0, semi);
        size_line = trim_ows(size_line);
        if (size_line.empty()) return -1;

        std::size_t chunk_len = 0;
        const auto [ptr, ec] = std::from_chars(size_line.data(), size_line.data() + size_line.size(), chunk_len, 16);
        if (ec != std::errc{} || ptr != size_line.data() + size_line.size()) return -1;
        rx_buf.erase(0, line_end + 2);

        if (chunk_len == 0) {
            // Consume trailing CRLF (or optional trailers ending with CRLFCRLF)
            while (true) {
                if (rx_buf.size() >= 2 && rx_buf[0] == '\r' && rx_buf[1] == '\n') {
                    rx_buf.erase(0, 2);
                    return 1;
                }
                const std::size_t trailer_end = rx_buf.find("\r\n\r\n");
                if (trailer_end != std::string::npos) {
                    rx_buf.erase(0, trailer_end + 4);
                    return 1;
                }
                if (rx_buf.size() > 8192) return -1;
                const int r = recv_chunk_interruptible(sock, rx_buf, running);
                if (r <= 0) return 0;
            }
        }

        if (chunk_len > max_body_bytes || out_body.size() > max_body_bytes - chunk_len) {
            return -2;
        }
        while (rx_buf.size() < chunk_len + 2) {
            const int r = recv_chunk_interruptible(sock, rx_buf, running);
            if (r <= 0) return 0;
        }
        if (rx_buf[chunk_len] != '\r' || rx_buf[chunk_len + 1] != '\n') return -1;
        out_body.append(rx_buf.data(), chunk_len);
        rx_buf.erase(0, chunk_len + 2);
    }
}

std::string extract_request_id(const nlohmann::json& msg) {
    if (!msg.contains("request_id") || msg["request_id"].is_null()) return "";
    const auto& rid = msg["request_id"];
    if (rid.is_string()) return rid.get<std::string>();
    if (rid.is_number_integer() || rid.is_number_unsigned() || rid.is_boolean()) return rid.dump();
    return "";
}

}  // namespace

struct HttpServer::ClientSlot {
    std::atomic<std::uintptr_t> sock{kInvalidHandle};
    std::atomic<bool> finished{false};
    std::thread th;
};

bool parse_performance_profile(std::string_view name, PerformanceProfile& out) noexcept {
    if (name == "auto")     { out = PerformanceProfile::Auto; return true; }
    if (name == "high")     { out = PerformanceProfile::High; return true; }
    if (name == "balanced") { out = PerformanceProfile::Balanced; return true; }
    return false;
}

std::string_view profile_to_string(PerformanceProfile p) noexcept {
    switch (p) {
        case PerformanceProfile::Auto:     return "auto";
        case PerformanceProfile::High:     return "high";
        case PerformanceProfile::Balanced: return "balanced";
    }
    return "balanced";
}

PerformanceProfile resolve_performance_profile(
    PerformanceProfile requested,
    unsigned int hardware_threads,
    bool has_dml_gpu) noexcept {
    (void)hardware_threads;
    if (requested != PerformanceProfile::Auto) return requested;
    return has_dml_gpu ? PerformanceProfile::High : PerformanceProfile::Balanced;
}

PerformanceProfile resolve_performance_profile(PerformanceProfile requested, unsigned int hardware_threads) noexcept {
    return resolve_performance_profile(requested, hardware_threads, hardware_threads >= 10);
}

int compute_worker_threads(PerformanceProfile resolved, unsigned int hardware_threads) noexcept {
    const int hw = static_cast<int>(std::max(1u, hardware_threads));
    switch (resolved) {
        case PerformanceProfile::High:
            return std::max(1, hw - 2);
        case PerformanceProfile::Balanced:
        case PerformanceProfile::Auto:
        default:
            return std::max(1, hw / 2);
    }
}

std::string sha1_raw(std::string_view input) {
    uint32_t h0 = 0x67452301u;
    uint32_t h1 = 0xEFCDAB89u;
    uint32_t h2 = 0x98BADCFEu;
    uint32_t h3 = 0x10325476u;
    uint32_t h4 = 0xC3D2E1F0u;

    std::vector<uint8_t> msg(input.begin(), input.end());
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) {
        msg.push_back(0x00u);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        msg.push_back(static_cast<uint8_t>((bit_len >> shift) & 0xFFu));
    }

    for (std::size_t offset = 0; offset < msg.size(); offset += 64u) {
        uint32_t w[80]{};
        for (int i = 0; i < 16; ++i) {
            const std::size_t idx = offset + static_cast<std::size_t>(i) * 4u;
            w[i] = (static_cast<uint32_t>(msg[idx]) << 24) |
                   (static_cast<uint32_t>(msg[idx + 1]) << 16) |
                   (static_cast<uint32_t>(msg[idx + 2]) << 8) |
                   static_cast<uint32_t>(msg[idx + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }

        uint32_t a = h0;
        uint32_t b = h1;
        uint32_t c = h2;
        uint32_t d = h3;
        uint32_t e = h4;

        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0;
            uint32_t k = 0;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const uint32_t temp = rotl32(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = rotl32(b, 30);
            b = a;
            a = temp;
        }

        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
    }

    std::string digest(20, '\0');
    const uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        digest[static_cast<std::size_t>(i) * 4 + 0] = static_cast<char>((hs[i] >> 24) & 0xFFu);
        digest[static_cast<std::size_t>(i) * 4 + 1] = static_cast<char>((hs[i] >> 16) & 0xFFu);
        digest[static_cast<std::size_t>(i) * 4 + 2] = static_cast<char>((hs[i] >> 8) & 0xFFu);
        digest[static_cast<std::size_t>(i) * 4 + 3] = static_cast<char>(hs[i] & 0xFFu);
    }
    return digest;
}

std::string base64_encode(const uint8_t* data, std::size_t len) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);

    for (std::size_t i = 0; i < len; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
        const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;

        out.push_back(kTable[(triple >> 18) & 0x3Fu]);
        out.push_back(kTable[(triple >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kTable[(triple >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kTable[triple & 0x3Fu] : '=');
    }
    return out;
}

std::string compute_websocket_accept(std::string_view client_key) {
    const std::string_view trimmed = trim_ows(client_key);
    std::string combined;
    combined.reserve(trimmed.size() + kWsMagicGuid.size());
    combined.append(trimmed);
    combined.append(kWsMagicGuid);
    const std::string digest = sha1_raw(combined);
    return base64_encode(reinterpret_cast<const uint8_t*>(digest.data()), digest.size());
}

std::vector<uint8_t> encode_websocket_frame(
    uint8_t opcode,
    std::string_view payload,
    bool mask,
    uint32_t mask_key) {
    std::vector<uint8_t> frame;
    const std::size_t n = payload.size();
    frame.reserve(2 + (n >= 126 ? (n <= 65535 ? 2 : 8) : 0) + (mask ? 4 : 0) + n);

    frame.push_back(static_cast<uint8_t>(0x80u | (opcode & 0x0Fu)));

    const uint8_t mask_bit = mask ? 0x80u : 0x00u;
    if (n <= 125) {
        frame.push_back(static_cast<uint8_t>(mask_bit | static_cast<uint8_t>(n)));
    } else if (n <= 65535) {
        frame.push_back(static_cast<uint8_t>(mask_bit | 126u));
        frame.push_back(static_cast<uint8_t>((n >> 8) & 0xFFu));
        frame.push_back(static_cast<uint8_t>(n & 0xFFu));
    } else {
        frame.push_back(static_cast<uint8_t>(mask_bit | 127u));
        const uint64_t n64 = static_cast<uint64_t>(n);
        for (int shift = 56; shift >= 0; shift -= 8) {
            frame.push_back(static_cast<uint8_t>((n64 >> shift) & 0xFFu));
        }
    }

    if (mask) {
        const std::array<uint8_t, 4> mb = {
            static_cast<uint8_t>((mask_key >> 24) & 0xFFu),
            static_cast<uint8_t>((mask_key >> 16) & 0xFFu),
            static_cast<uint8_t>((mask_key >> 8) & 0xFFu),
            static_cast<uint8_t>(mask_key & 0xFFu)
        };
        frame.insert(frame.end(), mb.begin(), mb.end());
        for (std::size_t i = 0; i < n; ++i) {
            frame.push_back(static_cast<uint8_t>(static_cast<uint8_t>(payload[i]) ^ mb[i % 4]));
        }
    } else {
        frame.insert(frame.end(),
                     reinterpret_cast<const uint8_t*>(payload.data()),
                     reinterpret_cast<const uint8_t*>(payload.data()) + n);
    }
    return frame;
}

WsParseStatus decode_websocket_frame(
    const uint8_t* data,
    std::size_t len,
    WsFrame& out_frame,
    std::size_t& out_bytes_consumed,
    std::size_t max_payload_bytes) {
    out_bytes_consumed = 0;
    if (len < 2) return WsParseStatus::Incomplete;

    const uint8_t b0 = data[0];
    const uint8_t b1 = data[1];
    if ((b0 & 0x70u) != 0) return WsParseStatus::Error;  // Reserved bits must be 0

    out_frame.fin = (b0 & 0x80u) != 0;
    out_frame.opcode = static_cast<uint8_t>(b0 & 0x0Fu);
    out_frame.masked = (b1 & 0x80u) != 0;

    uint64_t payload_len = b1 & 0x7Fu;
    std::size_t pos = 2;

    if (payload_len == 126) {
        if (len < pos + 2) return WsParseStatus::Incomplete;
        payload_len = (static_cast<uint64_t>(data[pos]) << 8) | static_cast<uint64_t>(data[pos + 1]);
        pos += 2;
    } else if (payload_len == 127) {
        if (len < pos + 8) return WsParseStatus::Incomplete;
        if ((data[pos] & 0x80u) != 0) return WsParseStatus::Error;
        payload_len = 0;
        for (int i = 0; i < 8; ++i) {
            payload_len = (payload_len << 8) | static_cast<uint64_t>(data[pos + i]);
        }
        pos += 8;
    }

    if (payload_len > max_payload_bytes) return WsParseStatus::Error;

    // RFC 6455 §5.5: control frames cannot be fragmented and payload <= 125 bytes
    if ((out_frame.opcode & 0x08u) != 0) {
        if (!out_frame.fin || payload_len > 125) return WsParseStatus::Error;
    }

    if (out_frame.masked) {
        if (len < pos + 4) return WsParseStatus::Incomplete;
        for (int i = 0; i < 4; ++i) out_frame.mask_key[i] = data[pos + i];
        pos += 4;
    } else {
        out_frame.mask_key.fill(0);
    }

    const std::size_t plen = static_cast<std::size_t>(payload_len);
    if (len - pos < plen) return WsParseStatus::Incomplete;

    out_frame.payload.resize(plen);
    if (out_frame.masked) {
        for (std::size_t i = 0; i < plen; ++i) {
            out_frame.payload[i] = static_cast<char>(data[pos + i] ^ out_frame.mask_key[i % 4]);
        }
    } else if (plen > 0) {
        std::memcpy(out_frame.payload.data(), data + pos, plen);
    }

    out_bytes_consumed = pos + plen;
    return WsParseStatus::Ok;
}

PerformanceProfile HttpServer::resolve_effective_profile(PerformanceProfile requested) const noexcept {
    if (requested != PerformanceProfile::Auto) {
        return requested;
    }
    const bool high_ready = config_.uaf_high_eval && config_.uaf_high_eval->is_ready();
    const bool bal_ready = config_.uaf_balanced_eval && config_.uaf_balanced_eval->is_ready();
    if (!high_ready && bal_ready) {
        return PerformanceProfile::Balanced;
    }
    if (high_ready && !bal_ready) {
        return PerformanceProfile::High;
    }
    return resolve_performance_profile(PerformanceProfile::Auto, hardware_threads_, hw_info_.has_dml_gpu);
}

HttpServer::HttpServer(const GameDatabase& db, const EngineRegistry& registry, HttpServerConfig config)
    : db_(db), registry_(registry), config_(std::move(config)) {
    hw_info_ = probe_hardware_info();
    hardware_threads_ = std::max(1u, hw_info_.logical_cores);
    PerformanceProfile requested = PerformanceProfile::Auto;
    if (!parse_performance_profile(config_.profile, requested)) {
        requested = PerformanceProfile::Auto;
    }
    resolved_profile_ = resolve_effective_profile(requested);
    worker_threads_ = compute_worker_threads(resolved_profile_, hardware_threads_);

#ifdef _WIN32
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0) {
        wsa_initialized_ = true;
    }
#endif
}

HttpServer::~HttpServer() {
    stop();
#ifdef _WIN32
    if (wsa_initialized_) {
        ::WSACleanup();
        wsa_initialized_ = false;
    }
#endif
}

std::string HttpServer::active_profile_name() const {
    return std::string(profile_to_string(resolved_profile_));
}

nlohmann::json HttpServer::build_health_json() const {
    nlohmann::json scenarios = nlohmann::json::array();
    if (registry_.has("ura")) scenarios.push_back("ura");
    if (registry_.has("uaf")) scenarios.push_back("uaf");

    const auto pick_active = [&]() -> const IUafEvaluator* {
        const auto high_any = (config_.uaf_high_eval && config_.uaf_high_eval->is_ready())
            ? config_.uaf_high_eval.get()
            : nullptr;
        const auto bal_any = (config_.uaf_balanced_eval && config_.uaf_balanced_eval->is_ready())
            ? config_.uaf_balanced_eval.get()
            : nullptr;
        if (resolved_profile_ == PerformanceProfile::Balanced) {
            if (bal_any) return bal_any;
            if (high_any) return high_any;
        } else {
            if (high_any) return high_any;
            if (bal_any) return bal_any;
        }
        return nullptr;
    };
    const IUafEvaluator* active_eval = pick_active();
    const std::string onnx_backend = (active_eval && active_eval->is_ready())
        ? std::string(active_eval->backend_name())
        : std::string("none (pure_mcts)");

    const bool uaf_high_ready = config_.uaf_high_eval && config_.uaf_high_eval->is_ready();
    const bool uaf_bal_ready = config_.uaf_balanced_eval && config_.uaf_balanced_eval->is_ready();
    const bool high_ready = uaf_high_ready;
    const bool bal_ready = uaf_bal_ready;
    const std::string high_backend = uaf_high_ready
        ? std::string(config_.uaf_high_eval->backend_name())
        : std::string("none");
    const std::string bal_backend = uaf_bal_ready
        ? std::string(config_.uaf_balanced_eval->backend_name())
        : std::string("none");

    return {
        {"status", "ok"},
        {"protocol_version", kProtocolVersion},
        {"scenarios", std::move(scenarios)},
        {"active_profile", active_profile_name()},
        {"hardware_threads", hardware_threads_},
        {"worker_threads", worker_threads_},
        {"onnx_backend", onnx_backend},
        {"hardware", {
            {"logical_cores", hw_info_.logical_cores},
            {"has_dml_gpu", hw_info_.has_dml_gpu},
            {"gpu_name", hw_info_.gpu_name},
            {"dedicated_vram_mb", hw_info_.dedicated_vram_mb}
        }},
        {"models", {
            {"high_ready", high_ready},
            {"high_backend", high_backend},
            {"balanced_ready", bal_ready},
            {"balanced_backend", bal_backend},
            {"uaf_high_ready", uaf_high_ready},
            {"uaf_balanced_ready", uaf_bal_ready}
        }},
        {"db", {
            {"support_cards", db_.support_cards.size()},
            {"umas", db_.umas.size()},
            {"races", db_.races.size()},
            {"events", db_.events.size()}
        }}
    };
}

HttpServer::PreparedInfer HttpServer::prepare_infer_request(const nlohmann::json& raw_req, bool is_event) const {
    PreparedInfer prep;
    if (!raw_req.is_object()) {
        prep.status_code = 400;
        prep.error_msg = "Request JSON must be an object";
        return prep;
    }

    if (raw_req.contains("protocol_version") && !raw_req["protocol_version"].is_null()) {
        if (!raw_req["protocol_version"].is_string()) {
            prep.status_code = 400;
            prep.error_msg = "'protocol_version' must be a string";
            return prep;
        }
        const std::string pver = raw_req["protocol_version"].get<std::string>();
        if (pver != "2.1" && pver != kProtocolVersion) {
            prep.status_code = 400;
            prep.error_msg = "Unsupported protocol_version: " + pver + " (expected 2.1 or 2.2)";
            return prep;
        }
    }

    if (raw_req.contains("uma") && !raw_req["uma"].is_null()) {
        if (!raw_req["uma"].is_object()) {
            prep.status_code = 400;
            prep.error_msg = "'uma' must be an object";
            return prep;
        }
        const auto& u = raw_req["uma"];
        if (u.contains("inheritance_blue") && !u["inheritance_blue"].is_null()) {
            const auto& ib = u["inheritance_blue"];
            if (!ib.is_array() || ib.size() != 5) {
                prep.status_code = 400;
                prep.error_msg = "'uma.inheritance_blue' must be an array of 5 integers";
                return prep;
            }
            int64_t sum = 0;
            for (int i = 0; i < 5; ++i) {
                if (!ib[i].is_number_integer()) {
                    prep.status_code = 400;
                    prep.error_msg = "'uma.inheritance_blue' entries must be integers";
                    return prep;
                }
                int64_t v = 0;
                if (ib[i].is_number_unsigned()) {
                    const uint64_t uv = ib[i].get<uint64_t>();
                    if (uv > 18u) {
                        prep.status_code = 400;
                        prep.error_msg = "'uma.inheritance_blue' entries must be in [0, 18]";
                        return prep;
                    }
                    v = static_cast<int64_t>(uv);
                } else {
                    v = ib[i].get<int64_t>();
                    if (v < 0 || v > 18) {
                        prep.status_code = 400;
                        prep.error_msg = "'uma.inheritance_blue' entries must be in [0, 18]";
                        return prep;
                    }
                }
                sum += v;
            }
            if (sum > 18) {
                prep.status_code = 400;
                prep.error_msg = "'uma.inheritance_blue' sum must be <= 18";
                return prep;
            }
        }
    }

    if (raw_req.contains("state") && !raw_req["state"].is_null()) {
        if (!raw_req["state"].is_object()) {
            prep.status_code = 400;
            prep.error_msg = "'state' must be an object";
            return prep;
        }
        const auto& st = raw_req["state"];
        auto validate_obs_int = [&](const char* val_key, const char* flag_key, int lo, int hi) -> bool {
            bool flag_val = false;
            if (st.contains(flag_key) && !st[flag_key].is_null()) {
                if (!st[flag_key].is_boolean()) {
                    prep.status_code = 400;
                    prep.error_msg = std::string("'state.") + flag_key + "' must be a boolean";
                    return false;
                }
                flag_val = st[flag_key].get<bool>();
            }
            const bool has_val = st.contains(val_key) && !st[val_key].is_null();
            if (flag_val && !has_val) {
                prep.status_code = 400;
                prep.error_msg = std::string("'state.") + val_key + "' is required when '" + flag_key + "' is true";
                return false;
            }
            if (has_val) {
                if (!st[val_key].is_number_integer()) {
                    prep.status_code = 400;
                    prep.error_msg = std::string("'state.") + val_key + "' must be an integer";
                    return false;
                }
                bool in_range = false;
                if (st[val_key].is_number_unsigned()) {
                    const uint64_t uv = st[val_key].get<uint64_t>();
                    in_range = (lo <= 0 || uv >= static_cast<uint64_t>(lo)) &&
                               (hi >= 0 && uv <= static_cast<uint64_t>(hi));
                } else {
                    const int64_t v = st[val_key].get<int64_t>();
                    in_range = (v >= static_cast<int64_t>(lo) && v <= static_cast<int64_t>(hi));
                }
                if (!in_range) {
                    prep.status_code = 400;
                    prep.error_msg = std::string("'state.") + val_key + "' must be in [" +
                                     std::to_string(lo) + ", " + std::to_string(hi) + "]";
                    return false;
                }
            }
            return true;
        };
        if (!validate_obs_int("director_bond", "director_bond_known", 0, 100) ||
            !validate_obs_int("reporter_bond", "reporter_bond_known", 0, 100) ||
            !validate_obs_int("unique_skill_level", "unique_skill_observed", 1, 4) ||
            !validate_obs_int("skill_score", "skill_score_observed", 0, 10000)) {
            return prep;
        }
    }

    if (!raw_req.contains("scenario") || !raw_req["scenario"].is_string()) {
        prep.status_code = 400;
        prep.error_msg = "Missing or non-string 'scenario' field";
        return prep;
    }
    prep.scenario = raw_req["scenario"].get<std::string>();
    if (!registry_.has(prep.scenario)) {
        prep.status_code = 400;
        prep.error_msg = "Unknown scenario: " + prep.scenario;
        return prep;
    }

    PerformanceProfile req_profile = resolved_profile_;
    if (raw_req.contains("search_config")) {
        if (!raw_req["search_config"].is_object()) {
            prep.status_code = 400;
            prep.error_msg = "'search_config' must be an object";
            return prep;
        }
        const auto& sc = raw_req["search_config"];
        if (sc.contains("performance_profile") && !sc["performance_profile"].is_null()) {
            if (!sc["performance_profile"].is_string()) {
                prep.status_code = 400;
                prep.error_msg = "'search_config.performance_profile' must be a string";
                return prep;
            }
            PerformanceProfile parsed = PerformanceProfile::Auto;
            const std::string pstr = sc["performance_profile"].get<std::string>();
            if (!parse_performance_profile(pstr, parsed)) {
                prep.status_code = 400;
                prep.error_msg = "Unknown performance_profile: " + pstr;
                return prep;
            }
            req_profile = resolve_effective_profile(parsed);
        }
    }

    prep.active_profile = std::string(profile_to_string(req_profile));
    prep.patched_request = raw_req;

    if (!prep.patched_request.contains("search_config") || !prep.patched_request["search_config"].is_object()) {
        prep.patched_request["search_config"] = nlohmann::json::object();
    }
    auto& sc_out = prep.patched_request["search_config"];
    sc_out["performance_profile"] = prep.active_profile;
    if (!sc_out.contains("num_threads") || sc_out["num_threads"].is_null()) {
        // Root-parallel MCTS splits simulations across independent trees; cap default trees at 4
        // so each tree stays deep enough for PUCT to override biased priors on high-core CPUs.
        const int max_root_trees = 4;
        sc_out["num_threads"] = std::min(compute_worker_threads(req_profile, hardware_threads_), max_root_trees);
    } else if (sc_out["num_threads"].is_number_integer()) {
        sc_out["num_threads"] = std::clamp(sc_out["num_threads"].get<int>(), 1, 64);
    }

    if (req_profile == PerformanceProfile::Balanced) {
        if (!sc_out.contains("max_depth") || sc_out["max_depth"].is_null()) {
            sc_out["max_depth"] = 3;
        }
        if (!sc_out.contains("nn_leaf_batch_size") || sc_out["nn_leaf_batch_size"].is_null()) {
            sc_out["nn_leaf_batch_size"] = 4;
        }
    } else {
        if (!sc_out.contains("max_depth") || sc_out["max_depth"].is_null()) {
            sc_out["max_depth"] = 5;
        }
        if (!sc_out.contains("nn_leaf_batch_size") || sc_out["nn_leaf_batch_size"].is_null()) {
            sc_out["nn_leaf_batch_size"] = 8;
        }
    }

    if (is_event) {
        if (!raw_req.contains("event_context") || !raw_req["event_context"].is_object()) {
            prep.status_code = 400;
            prep.error_msg = "Missing or invalid 'event_context' object";
            return prep;
        }
        const auto& ec = raw_req["event_context"];
        if (ec.contains("event_phase") && !ec["event_phase"].is_null()) {
            if (!ec["event_phase"].is_string()) {
                prep.status_code = 400;
                prep.error_msg = "'event_context.event_phase' must be a string ('pre_deal' or 'post_deal')";
                return prep;
            }
            const std::string ep = ec["event_phase"].get<std::string>();
            if (ep != "pre_deal" && ep != "post_deal") {
                prep.status_code = 400;
                prep.error_msg = "Invalid 'event_context.event_phase': " + ep + " (expected 'pre_deal' or 'post_deal')";
                return prep;
            }
        }
        const bool has_inline_options = ec.contains("options") && ec["options"].is_array() && !ec["options"].empty();
        const std::string eid = (ec.contains("event_id") && ec["event_id"].is_string())
            ? ec["event_id"].get<std::string>()
            : std::string{};
        const bool has_db_event = !eid.empty() && (db_.find_event(eid) != nullptr);
        if (!has_inline_options && !has_db_event) {
            prep.status_code = 400;
            prep.error_msg = eid.empty()
                ? "event_context requires non-empty 'options' or a known 'event_id'"
                : ("Unknown event_id and no inline options provided: " + eid);
            return prep;
        }
    }

    prep.status_code = 200;
    return prep;
}

nlohmann::json HttpServer::execute_prepared_infer(const PreparedInfer& prep, bool is_event, int& out_status) const {
    auto engine = registry_.create(prep.scenario);
    if (!engine) {
        out_status = 400;
        return {
            {"error", "Scenario engine not registered: " + prep.scenario},
            {"protocol_version", kProtocolVersion},
            {"active_profile", prep.active_profile}
        };
    }

    nlohmann::json resp;
    try {
        resp = is_event
            ? engine->infer_event(prep.patched_request, db_)
            : engine->infer_turn(prep.patched_request, db_);
    } catch (const std::exception& e) {
        out_status = 400;
        return {
            {"error", std::string("Invalid request payload: ") + e.what()},
            {"protocol_version", kProtocolVersion},
            {"active_profile", prep.active_profile}
        };
    }

    if (!resp.is_object()) {
        out_status = 500;
        return {
            {"error", "Engine returned non-object response"},
            {"protocol_version", kProtocolVersion},
            {"active_profile", prep.active_profile}
        };
    }

    resp["protocol_version"] = kProtocolVersion;
    resp["active_profile"] = prep.active_profile;
    out_status = resp.contains("error") ? 400 : 200;
    return resp;
}

HttpResponse HttpServer::handle_http_request(const HttpRequest& req) const {
    if (req.method == "OPTIONS") {
        HttpResponse resp;
        resp.status_code = 204;
        resp.status_text = http_status_reason(204);
        add_cors_headers(resp);
        resp.headers["Access-Control-Max-Age"] = "86400";
        return resp;
    }

    if (req.path == "/api/v1/health") {
        if (req.method != "GET") {
            HttpResponse resp = make_json_response(405, {
                {"error", "Method not allowed"},
                {"protocol_version", kProtocolVersion}
            });
            resp.headers["Allow"] = "GET, OPTIONS";
            return resp;
        }
        return make_json_response(200, build_health_json());
    }

    if (req.path == "/api/v1/infer/turn" || req.path == "/api/v1/infer/event") {
        if (req.method != "POST") {
            HttpResponse resp = make_json_response(405, {
                {"error", "Method not allowed"},
                {"protocol_version", kProtocolVersion}
            });
            resp.headers["Allow"] = "POST, OPTIONS";
            return resp;
        }
        if (req.body.size() > config_.max_body_bytes) {
            return make_json_response(413, {
                {"error", "Request body exceeds 2MB limit"},
                {"protocol_version", kProtocolVersion}
            });
        }
        nlohmann::json raw_req;
        try {
            raw_req = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            return make_json_response(400, {
                {"error", std::string("Invalid JSON: ") + e.what()},
                {"protocol_version", kProtocolVersion}
            });
        }

        const bool is_event = (req.path == "/api/v1/infer/event");
        const PreparedInfer prep = prepare_infer_request(raw_req, is_event);
        if (prep.status_code != 200) {
            return make_json_response(prep.status_code, {
                {"error", prep.error_msg},
                {"protocol_version", kProtocolVersion}
            });
        }

        int status = 200;
        nlohmann::json result = execute_prepared_infer(prep, is_event, status);
        return make_json_response(status, result);
    }

    if (req.path == "/ws" || req.path == "/api/v1/ws") {
        if (req.method != "GET") {
            HttpResponse resp = make_json_response(405, {
                {"error", "Method not allowed"},
                {"protocol_version", kProtocolVersion}
            });
            resp.headers["Allow"] = "GET, OPTIONS";
            return resp;
        }
        return make_json_response(400, {
            {"error", "WebSocket upgrade required on this endpoint"},
            {"protocol_version", kProtocolVersion}
        });
    }

    return make_json_response(404, {
        {"error", "Not found"},
        {"path", req.path},
        {"protocol_version", kProtocolVersion}
    });
}

bool HttpServer::start(std::string* error_msg) {
    if (running_.load(std::memory_order_acquire)) {
        return true;
    }

#ifdef _WIN32
    if (!wsa_initialized_) {
        if (error_msg) *error_msg = "Winsock initialization failed";
        return false;
    }
#endif

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    const std::string port_str = std::to_string(config_.port);
    addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(config_.host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        if (error_msg) {
            *error_msg = "Failed to resolve host '" + config_.host + "': " + std::to_string(gai);
        }
        return false;
    }

    NativeSocket sock = kInvalidSock;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        NativeSocket cand = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (cand == kInvalidSock) continue;

#ifdef _WIN32
        BOOL excl = TRUE;
        ::setsockopt(cand, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof(excl));
#else
        int reuse = 1;
        ::setsockopt(cand, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif

        if (::bind(cand, rp->ai_addr, static_cast<int>(rp->ai_addrlen)) == 0) {
            sock = cand;
            break;
        }
        close_native_socket(cand);
    }
    ::freeaddrinfo(res);

    if (sock == kInvalidSock) {
        if (error_msg) {
            *error_msg = "Failed to bind " + config_.host + ":" + port_str;
        }
        return false;
    }

    if (::listen(sock, SOMAXCONN) != 0) {
        close_native_socket(sock);
        if (error_msg) {
            *error_msg = "Failed to listen on " + config_.host + ":" + port_str;
        }
        return false;
    }

    sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    if (::getsockname(sock, reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
        if (ss.ss_family == AF_INET) {
            const auto* a4 = reinterpret_cast<const sockaddr_in*>(&ss);
            bound_port_.store(ntohs(a4->sin_port), std::memory_order_release);
        } else if (ss.ss_family == AF_INET6) {
            const auto* a6 = reinterpret_cast<const sockaddr_in6*>(&ss);
            bound_port_.store(ntohs(a6->sin6_port), std::memory_order_release);
        }
    } else {
        bound_port_.store(config_.port, std::memory_order_release);
    }

    listen_sock_.store(to_handle(sock), std::memory_order_release);
    running_.store(true, std::memory_order_release);
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return true;
}

void HttpServer::stop() {
    const bool was_running = running_.exchange(false, std::memory_order_acq_rel);
    const std::uintptr_t lhandle = listen_sock_.exchange(kInvalidHandle, std::memory_order_acq_rel);
    if (lhandle != kInvalidHandle) {
        NativeSocket ls = from_handle(lhandle);
        shutdown_native_socket(ls);
        close_native_socket(ls);
    }

    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        for (auto& slot : clients_) {
            const std::uintptr_t ch = slot->sock.load(std::memory_order_acquire);
            if (ch != kInvalidHandle) {
                shutdown_native_socket(from_handle(ch));
            }
        }
    }

    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }

    std::vector<std::unique_ptr<ClientSlot>> remaining;
    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        remaining = std::move(clients_);
    }
    for (auto& slot : remaining) {
        if (slot->th.joinable()) {
            slot->th.join();
        }
    }

    if (was_running) {
        bound_port_.store(0, std::memory_order_release);
    }
}

void HttpServer::reap_finished_clients_locked() {
    auto it = clients_.begin();
    while (it != clients_.end()) {
        if ((*it)->finished.load(std::memory_order_acquire)) {
            if ((*it)->th.joinable()) {
                (*it)->th.join();
            }
            it = clients_.erase(it);
        } else {
            ++it;
        }
    }
}

void HttpServer::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        const std::uintptr_t lhandle = listen_sock_.load(std::memory_order_acquire);
        if (lhandle == kInvalidHandle) break;
        const NativeSocket ls = from_handle(lhandle);

        const int ready = wait_readable(ls, 150);
        if (ready == 0) continue;
        if (ready < 0) {
            if (!running_.load(std::memory_order_acquire)) break;
            continue;
        }

        sockaddr_storage client_addr{};
        socklen_t addr_len = sizeof(client_addr);
        NativeSocket cs = ::accept(ls, reinterpret_cast<sockaddr*>(&client_addr), &addr_len);
        if (cs == kInvalidSock) {
            if (!running_.load(std::memory_order_acquire)) break;
            continue;
        }

        int nodelay = 1;
        ::setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

        std::lock_guard<std::mutex> lock(clients_mutex_);
        reap_finished_clients_locked();
        if (static_cast<int>(clients_.size()) >= config_.max_connections) {
            close_native_socket(cs);
            continue;
        }

        auto slot = std::make_unique<ClientSlot>();
        const std::uintptr_t chandle = to_handle(cs);
        slot->sock.store(chandle, std::memory_order_release);
        ClientSlot* raw_slot = slot.get();
        slot->th = std::thread([this, raw_slot, chandle]() {
            handle_client(chandle);
            std::uintptr_t to_close = kInvalidHandle;
            {
                std::lock_guard<std::mutex> lk(clients_mutex_);
                to_close = raw_slot->sock.exchange(kInvalidHandle, std::memory_order_acq_rel);
            }
            if (to_close != kInvalidHandle) {
                close_native_socket(from_handle(to_close));
            }
            raw_slot->finished.store(true, std::memory_order_release);
        });
        clients_.push_back(std::move(slot));
    }
}

void HttpServer::handle_client(std::uintptr_t sock_handle) {
    const NativeSocket sock = from_handle(sock_handle);
    std::string rx_buf;

    while (running_.load(std::memory_order_acquire)) {
        std::size_t hdr_end = rx_buf.find("\r\n\r\n");
        while (hdr_end == std::string::npos) {
            if (rx_buf.size() > kMaxHeaderBytes) {
                const HttpResponse bad = make_json_response(400, {{"error", "HTTP header too large"}});
                (void)send_all_str(sock, serialize_http_response(bad));
                return;
            }
            const int r = recv_chunk_interruptible(sock, rx_buf, running_);
            if (r <= 0) return;
            hdr_end = rx_buf.find("\r\n\r\n");
        }

        HttpRequest req;
        const std::string_view hdr_block(rx_buf.data(), hdr_end);
        if (!parse_http_header_block(hdr_block, req)) {
            const HttpResponse bad = make_json_response(400, {{"error", "Malformed HTTP request"}});
            (void)send_all_str(sock, serialize_http_response(bad));
            return;
        }
        rx_buf.erase(0, hdr_end + 4);

        // Check WebSocket upgrade on /ws and /api/v1/ws
        if ((req.path == "/ws" || req.path == "/api/v1/ws") && req.method == "GET") {
            auto upg_it = req.headers.find("upgrade");
            auto key_it = req.headers.find("sec-websocket-key");
            const bool is_ws_upgrade =
                upg_it != req.headers.end() &&
                to_lower_ascii(trim_ows(upg_it->second)) == "websocket" &&
                header_contains_token(req.headers, "connection", "upgrade") &&
                key_it != req.headers.end() &&
                !trim_ows(key_it->second).empty();

            if (is_ws_upgrade) {
                HttpResponse hs;
                hs.status_code = 101;
                hs.status_text = http_status_reason(101);
                hs.headers["Upgrade"] = "websocket";
                hs.headers["Connection"] = "Upgrade";
                hs.headers["Sec-WebSocket-Accept"] = compute_websocket_accept(key_it->second);
                add_cors_headers(hs);
                if (!send_all_str(sock, serialize_http_response(hs))) return;
                handle_websocket_session(sock_handle, rx_buf);
                return;
            }
        }

        bool force_close = header_contains_token(req.headers, "connection", "close");

        if (header_contains_token(req.headers, "transfer-encoding", "chunked")) {
            const int cr = read_chunked_body(sock, rx_buf, running_, config_.max_body_bytes, req.body);
            if (cr == -2) {
                HttpResponse resp = make_json_response(413, {
                    {"error", "Request body exceeds 2MB limit"},
                    {"protocol_version", kProtocolVersion}
                });
                resp.headers["Connection"] = "close";
                (void)send_all_str(sock, serialize_http_response(resp));
                return;
            }
            if (cr == -1) {
                HttpResponse resp = make_json_response(400, {
                    {"error", "Malformed chunked request body"},
                    {"protocol_version", kProtocolVersion}
                });
                resp.headers["Connection"] = "close";
                (void)send_all_str(sock, serialize_http_response(resp));
                return;
            }
            if (cr == 0) return;
        } else if (auto cl_it = req.headers.find("content-length"); cl_it != req.headers.end()) {
            std::size_t content_len = 0;
            if (!parse_strict_size(cl_it->second, content_len)) {
                HttpResponse resp = make_json_response(400, {
                    {"error", "Invalid Content-Length header"},
                    {"protocol_version", kProtocolVersion}
                });
                resp.headers["Connection"] = "close";
                (void)send_all_str(sock, serialize_http_response(resp));
                return;
            }
            if (content_len > config_.max_body_bytes) {
                HttpResponse resp = make_json_response(413, {
                    {"error", "Request body exceeds 2MB limit"},
                    {"protocol_version", kProtocolVersion}
                });
                resp.headers["Connection"] = "close";
                (void)send_all_str(sock, serialize_http_response(resp));
                return;
            }
            while (rx_buf.size() < content_len) {
                const int r = recv_chunk_interruptible(sock, rx_buf, running_);
                if (r <= 0) return;
            }
            req.body.assign(rx_buf.data(), content_len);
            rx_buf.erase(0, content_len);
        }

        HttpResponse resp = handle_http_request(req);
        if (resp.status_code == 413) force_close = true;
        resp.headers["Connection"] = force_close ? "close" : "keep-alive";

        if (!send_all_str(sock, serialize_http_response(resp))) return;
        if (force_close) return;
    }
}

void HttpServer::handle_websocket_session(std::uintptr_t sock_handle, std::string& rx_buf) {
    const NativeSocket sock = from_handle(sock_handle);
    auto send_ws = [&](uint8_t opcode, std::string_view payload) -> bool {
        const auto bytes = encode_websocket_frame(opcode, payload, false);
        return send_all(sock, bytes.data(), bytes.size());
    };
    auto send_ws_json = [&](const nlohmann::json& j) -> bool {
        return send_ws(0x1u, j.dump());
    };

    std::string frag_buf;
    bool in_frag = false;

    while (running_.load(std::memory_order_acquire)) {
        WsFrame frame;
        std::size_t consumed = 0;
        const WsParseStatus st = decode_websocket_frame(
            reinterpret_cast<const uint8_t*>(rx_buf.data()),
            rx_buf.size(),
            frame,
            consumed,
            config_.max_body_bytes);

        if (st == WsParseStatus::Error) {
            const std::string close_payload("\x03\xEA", 2);  // 1002 Protocol error
            (void)send_ws(0x8u, close_payload);
            return;
        }
        if (st == WsParseStatus::Incomplete) {
            const int r = recv_chunk_interruptible(sock, rx_buf, running_);
            if (r <= 0) return;
            continue;
        }
        rx_buf.erase(0, consumed);

        if (frame.opcode == 0x8u) {
            std::string close_reply;
            if (frame.payload.size() >= 2) {
                close_reply = frame.payload.substr(0, 2);
            }
            (void)send_ws(0x8u, close_reply);
            return;
        }
        if (frame.opcode == 0x9u) {
            if (!send_ws(0xAu, frame.payload)) return;
            continue;
        }
        if (frame.opcode == 0xAu) {
            continue;
        }
        if (frame.opcode == 0x2u) {
            (void)send_ws_json({
                {"type", "error"},
                {"request_id", ""},
                {"protocol_version", kProtocolVersion},
                {"error", "Binary WebSocket frames are not supported; use UTF-8 JSON text frames"}
            });
            continue;
        }
        if (frame.opcode == 0x1u) {
            if (in_frag) {
                const std::string close_payload("\x03\xEA", 2);
                (void)send_ws(0x8u, close_payload);
                return;
            }
            frag_buf = std::move(frame.payload);
            if (!frame.fin) {
                in_frag = true;
                continue;
            }
        } else if (frame.opcode == 0x0u) {
            if (!in_frag || frag_buf.size() + frame.payload.size() > config_.max_body_bytes) {
                const std::string close_payload("\x03\xEA", 2);
                (void)send_ws(0x8u, close_payload);
                return;
            }
            frag_buf.append(frame.payload);
            if (!frame.fin) continue;
            in_frag = false;
        } else {
            const std::string close_payload("\x03\xEA", 2);
            (void)send_ws(0x8u, close_payload);
            return;
        }

        nlohmann::json msg;
        try {
            msg = nlohmann::json::parse(frag_buf);
        } catch (const std::exception& e) {
            if (!send_ws_json({
                    {"type", "error"},
                    {"request_id", ""},
                    {"protocol_version", kProtocolVersion},
                    {"error", std::string("Invalid JSON: ") + e.what()}
                })) {
                return;
            }
            continue;
        }

        if (!msg.is_object()) {
            if (!send_ws_json({
                    {"type", "error"},
                    {"request_id", ""},
                    {"protocol_version", kProtocolVersion},
                    {"error", "WebSocket message must be a JSON object"}
                })) {
                return;
            }
            continue;
        }

        const std::string request_id = extract_request_id(msg);
        std::string op_type;
        if (msg.contains("type") && msg["type"].is_string()) {
            op_type = msg["type"].get<std::string>();
        } else if (msg.contains("endpoint") && msg["endpoint"].is_string()) {
            const std::string ep = msg["endpoint"].get<std::string>();
            if (ep == "/api/v1/health" || ep == "health") op_type = "health";
            else if (ep == "/api/v1/infer/turn" || ep == "infer_turn") op_type = "infer_turn";
            else if (ep == "/api/v1/infer/event" || ep == "infer_event") op_type = "infer_event";
        }

        if (op_type == "health") {
            if (!send_ws_json({
                    {"type", "result"},
                    {"request_id", request_id},
                    {"protocol_version", kProtocolVersion},
                    {"data", build_health_json()}
                })) {
                return;
            }
            continue;
        }

        if (op_type == "infer_turn" || op_type == "infer_event") {
            const bool is_event = (op_type == "infer_event");
            const nlohmann::json& payload =
                (msg.contains("payload") && msg["payload"].is_object()) ? msg["payload"] : msg;

            const PreparedInfer prep = prepare_infer_request(payload, is_event);
            if (prep.status_code != 200) {
                if (!send_ws_json({
                        {"type", "error"},
                        {"request_id", request_id},
                        {"protocol_version", kProtocolVersion},
                        {"error", prep.error_msg}
                    })) {
                    return;
                }
                continue;
            }

            if (!send_ws_json({
                    {"type", "progress"},
                    {"request_id", request_id},
                    {"protocol_version", kProtocolVersion},
                    {"stage", "searching"},
                    {"scenario", prep.scenario},
                    {"active_profile", prep.active_profile},
                    {"progress", 0.0}
                })) {
                return;
            }

            int status = 200;
            nlohmann::json res = execute_prepared_infer(prep, is_event, status);
            if (status != 200) {
                if (!send_ws_json({
                        {"type", "error"},
                        {"request_id", request_id},
                        {"protocol_version", kProtocolVersion},
                        {"error", res.value("error", std::string("Inference failed"))},
                        {"data", std::move(res)}
                    })) {
                    return;
                }
            } else {
                if (!send_ws_json({
                        {"type", "result"},
                        {"request_id", request_id},
                        {"protocol_version", kProtocolVersion},
                        {"data", std::move(res)}
                    })) {
                    return;
                }
            }
            continue;
        }

        if (!send_ws_json({
                {"type", "error"},
                {"request_id", request_id},
                {"protocol_version", kProtocolVersion},
                {"error", "Unknown WebSocket message type: " + op_type}
            })) {
            return;
        }
    }
}

}  // namespace uma
