// Minimal, dependency-free unit-test framework.
//
// Provides a tiny registration/assertion harness so the sample code in this
// repository can be unit tested with a stock C++ compiler, without pulling in
// any third-party testing dependency. Tests are registered with TEST_CASE and
// run by calling test_framework::run_all() from main().
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>

namespace test_framework {

struct test_case_t {
  const char* name;
  void (*fn)();
};

inline std::vector<test_case_t>& registry() {
  static std::vector<test_case_t> cases;
  return cases;
}

// Number of failed checks in the currently running test.
inline int& current_failures() {
  static int failures = 0;
  return failures;
}

struct registrar_t {
  registrar_t(const char* name, void (*fn)()) {
    registry().push_back({ name, fn });
  }
};

inline void report_failure(const char* file, int line, const std::string& msg) {
  ++current_failures();
  std::printf("    FAIL %s:%d: %s\n", file, line, msg.c_str());
}

inline int run_all() {
  int failed_tests = 0;
  for(const test_case_t& tc : registry()) {
    current_failures() = 0;
    std::printf("[ RUN  ] %s\n", tc.name);
    tc.fn();
    if(current_failures()) {
      ++failed_tests;
      std::printf("[ FAIL ] %s (%d check(s) failed)\n", tc.name,
        current_failures());
    } else {
      std::printf("[  OK  ] %s\n", tc.name);
    }
  }

  int total = (int)registry().size();
  std::printf("\n%d/%d test(s) passed.\n", total - failed_tests, total);
  return failed_tests ? 1 : 0;
}

} // namespace test_framework

#define TEST_CASE(name)                                                        \
  static void name();                                                          \
  static ::test_framework::registrar_t registrar_##name(#name, name);          \
  static void name()

#define CHECK(cond)                                                            \
  do {                                                                         \
    if(!(cond))                                                                \
      ::test_framework::report_failure(__FILE__, __LINE__,                     \
        std::string("CHECK(") + #cond + ") failed");                          \
  } while(0)

#define CHECK_EQ(a, b)                                                         \
  do {                                                                         \
    auto va__ = (a);                                                           \
    auto vb__ = (b);                                                           \
    if(!(va__ == vb__))                                                        \
      ::test_framework::report_failure(__FILE__, __LINE__,                     \
        std::string("CHECK_EQ(") + #a + ", " + #b + ") failed: " +            \
        std::to_string(va__) + " != " + std::to_string(vb__));                \
  } while(0)

#define CHECK_FLOAT_EQ(a, b, eps)                                              \
  do {                                                                         \
    double va__ = (double)(a);                                                 \
    double vb__ = (double)(b);                                                 \
    if(std::fabs(va__ - vb__) > (eps))                                         \
      ::test_framework::report_failure(__FILE__, __LINE__,                     \
        std::string("CHECK_FLOAT_EQ(") + #a + ", " + #b + ") failed: " +      \
        std::to_string(va__) + " vs " + std::to_string(vb__));                \
  } while(0)
