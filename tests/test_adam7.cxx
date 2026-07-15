// Unit tests for shadertoy/adam7.hxx (Adam7 interlacing traversal).
//
// adam7_t::process walks the 64 sub-positions of every 8x8 block in an image
// in Adam7 interlace order, invoking a callback func(x, y, sx, sy) for each
// point. These tests pin down the traversal's coverage, ordering, section
// sizes, thread partitioning and early-exit behaviour.
#include "test_framework.hxx"

#include <cassert>  // adam7.hxx uses assert() but relies on its includer for it
#include "../shadertoy/adam7.hxx"

#include <set>
#include <vector>
#include <utility>

namespace {

struct point_t {
  int x, y, sx, sy;
};

// Collect every callback invocation into a vector.
std::vector<point_t> collect(adam7_t a, int tid, int num_threads,
  int num_levels, bool interlace) {

  std::vector<point_t> out;
  auto func = [&](int x, int y, int sx, int sy) {
    out.push_back({ x, y, sx, sy });
    return true;
  };
  a.process(tid, num_threads, num_levels, interlace, func);
  return out;
}

} // namespace

// A single 8x8 block, all 7 levels: the traversal must visit each of the 64
// pixels of the block exactly once (Adam7 is a permutation of the 8x8 grid).
TEST_CASE(adam7_single_block_full_coverage) {
  adam7_t a { 1, 1 };
  std::vector<point_t> pts = collect(a, 0, 1, 7, true);

  CHECK_EQ((int)pts.size(), 64);

  std::set<std::pair<int, int>> unique;
  for(const point_t& p : pts) {
    CHECK(p.x >= 0 && p.x < 8);
    CHECK(p.y >= 0 && p.y < 8);
    unique.insert({ p.x, p.y });
  }
  CHECK_EQ((int)unique.size(), 64);
}

// The number of points emitted for the first N levels is the running sum of
// { 1, 1, 2, 4, 8, 16, 32 }.
TEST_CASE(adam7_points_per_level_prefix_sums) {
  const int expected[8] = { 0, 1, 2, 4, 8, 16, 32, 64 };
  adam7_t a { 1, 1 };
  for(int levels = 1; levels <= 7; ++levels) {
    std::vector<point_t> pts = collect(a, 0, 1, levels, true);
    CHECK_EQ((int)pts.size(), expected[levels]);
  }
}

// First level always emits exactly one point at the block origin.
TEST_CASE(adam7_first_point_is_origin) {
  adam7_t a { 1, 1 };
  std::vector<point_t> pts = collect(a, 0, 1, 1, true);
  CHECK_EQ((int)pts.size(), 1);
  CHECK_EQ(pts[0].x, 0);
  CHECK_EQ(pts[0].y, 0);
}

// In interlace mode the section size shrinks per level following
// section_size_x = { 8,4,4,2,2,1,1 }, section_size_y = { 8,8,4,4,2,2,1 }.
TEST_CASE(adam7_interlace_section_sizes) {
  const int sx[7] = { 8, 4, 4, 2, 2, 1, 1 };
  const int sy[7] = { 8, 8, 4, 4, 2, 2, 1 };

  adam7_t a { 1, 1 };
  // Level L begins at prefix count; sample the first point of each level.
  const int prefix[7] = { 0, 1, 2, 4, 8, 16, 32 };
  std::vector<point_t> pts = collect(a, 0, 1, 7, true);
  for(int level = 0; level < 7; ++level) {
    const point_t& p = pts[prefix[level]];
    CHECK_EQ(p.sx, sx[level]);
    CHECK_EQ(p.sy, sy[level]);
  }
}

// In non-interlace mode every point uses the section size of the final level
// (index num_levels - 1), regardless of which level emitted it.
TEST_CASE(adam7_non_interlace_uses_last_level_section) {
  const int sx[7] = { 8, 4, 4, 2, 2, 1, 1 };
  const int sy[7] = { 8, 8, 4, 4, 2, 2, 1 };

  for(int levels = 1; levels <= 7; ++levels) {
    adam7_t a { 1, 1 };
    std::vector<point_t> pts = collect(a, 0, 1, levels, false);
    for(const point_t& p : pts) {
      CHECK_EQ(p.sx, sx[levels - 1]);
      CHECK_EQ(p.sy, sy[levels - 1]);
    }
  }
}

// Multiple blocks: coordinates are offset by 8*blockIndex and the whole image
// grid is covered exactly once.
TEST_CASE(adam7_multi_block_coverage) {
  adam7_t a { 3, 2 };  // 3x2 blocks -> 24x16 pixels
  std::vector<point_t> pts = collect(a, 0, 1, 7, true);

  CHECK_EQ((int)pts.size(), 64 * 3 * 2);

  std::set<std::pair<int, int>> unique;
  for(const point_t& p : pts) {
    CHECK(p.x >= 0 && p.x < 24);
    CHECK(p.y >= 0 && p.y < 16);
    unique.insert({ p.x, p.y });
  }
  CHECK_EQ((int)unique.size(), 24 * 16);
}

// Thread partitioning: the union of points visited by all threads equals the
// single-threaded traversal, with no duplicates across threads.
TEST_CASE(adam7_thread_partition_is_complete_and_disjoint) {
  adam7_t a { 4, 3 };  // 12 blocks
  const int num_threads = 4;

  std::set<std::pair<int, int>> single;
  for(const point_t& p : collect(a, 0, 1, 7, true))
    single.insert({ p.x, p.y });

  std::set<std::pair<int, int>> combined;
  int total = 0;
  for(int tid = 0; tid < num_threads; ++tid) {
    std::vector<point_t> pts = collect(a, tid, num_threads, 7, true);
    total += (int)pts.size();
    for(const point_t& p : pts) {
      auto res = combined.insert({ p.x, p.y });
      CHECK(res.second);  // no duplicate across threads
    }
  }

  CHECK_EQ(total, (int)single.size());
  CHECK(combined == single);
}

// Early exit: when the callback returns false, process stops immediately and
// returns false; the callback is invoked exactly the number of times allowed.
TEST_CASE(adam7_early_exit) {
  adam7_t a { 2, 2 };
  int calls = 0;
  const int stop_after = 5;
  auto func = [&](int, int, int, int) {
    ++calls;
    return calls < stop_after;
  };
  bool completed = a.process(0, 1, 7, true, func);
  CHECK(!completed);
  CHECK_EQ(calls, stop_after);
}

// When the callback always succeeds, process returns true.
TEST_CASE(adam7_completes_returns_true) {
  adam7_t a { 1, 1 };
  auto func = [](int, int, int, int) { return true; };
  bool completed = a.process(0, 1, 7, true, func);
  CHECK(completed);
}
