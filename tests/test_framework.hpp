#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace uma::test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}

struct Registrar {
    Registrar(std::string name, std::function<void()> fn) {
        registry().push_back({std::move(name), std::move(fn)});
    }
};

inline int& fail_count() {
    static int cnt = 0;
    return cnt;
}

inline void check(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        fail_count()++;
        std::cerr << "  [FAIL] " << file << ":" << line << " (" << expr << ")\n";
    }
}

inline void check_near(double a, double b, double eps, const char* expr_a, const char* expr_b, const char* file, int line) {
    if (std::isnan(a) || std::isnan(b) || std::abs(a - b) > eps) {
        fail_count()++;
        std::cerr << "  [FAIL] " << file << ":" << line << " (" << expr_a << "=" << a
                  << " vs " << expr_b << "=" << b << ", eps=" << eps << ")\n";
    }
}

inline int run_all() {
    int passed = 0;
    int failed = 0;
    for (const auto& tc : registry()) {
        const int before = fail_count();
        tc.fn();
        if (fail_count() == before) {
            passed++;
            std::cout << "[PASS] " << tc.name << "\n";
        } else {
            failed++;
            std::cout << "[FAIL] " << tc.name << "\n";
        }
    }
    std::cout << "\nSummary: " << passed << " passed, " << failed << " failed.\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace uma::test

#define UMA_TEST(name)                                                       \
    static void test_fn_##name();                                            \
    static uma::test::Registrar reg_##name(#name, test_fn_##name);           \
    static void test_fn_##name()

#define EXPECT_TRUE(cond) uma::test::check((cond), #cond, __FILE__, __LINE__)
#define EXPECT_EQ(a, b) uma::test::check((a) == (b), #a " == " #b, __FILE__, __LINE__)
#define EXPECT_NE(a, b) uma::test::check((a) != (b), #a " != " #b, __FILE__, __LINE__)
#define EXPECT_GT(a, b) uma::test::check((a) > (b), #a " > " #b, __FILE__, __LINE__)
#define EXPECT_GE(a, b) uma::test::check((a) >= (b), #a " >= " #b, __FILE__, __LINE__)
#define EXPECT_LT(a, b) uma::test::check((a) < (b), #a " < " #b, __FILE__, __LINE__)
#define EXPECT_LE(a, b) uma::test::check((a) <= (b), #a " <= " #b, __FILE__, __LINE__)
#define EXPECT_NEAR(a, b, eps) uma::test::check_near((a), (b), (eps), #a, #b, __FILE__, __LINE__)
