// Test runner entry point. Individual TEST_CASE definitions self-register into
// the framework's registry via static initialisers, so main just runs them.
#include "test_framework.hxx"

int main() {
  return test_framework::run_all();
}
