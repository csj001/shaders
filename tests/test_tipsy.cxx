// Unit tests for nbody/tipsy.h (read_tipsy_file).
//
// read_tipsy_file parses a "tipsy" binary particle dump into position and
// velocity arrays. It reads a header, then NTotal particles (the first ndark
// as dark_particle records and the remainder as star_particle records), maps
// their fields onto a real4-like struct, and finally pads the arrays up to a
// multiple of 256 bodies with zeroed entries.
//
// These tests write a synthetic dump to a temp file (reusing the structs
// declared in tipsy.h so the on-disk layout always matches the reader) and
// assert on the parsed output.
#include "test_framework.hxx"
#include "../nbody/tipsy.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

// Minimal stand-in for the CUDA float4 the sample normally uses.
struct real4 {
  float x, y, z, w;
};

std::string temp_path(const char* name) {
  return std::string("/tmp/") + name;
}

// Write a header followed by `darks` dark particles and `stars` star
// particles. Field values are derived from the particle index so the reader's
// field mapping can be verified.
void write_dump(const std::string& path, int darks, int stars) {
  dump h {};
  h.time = 1.5;
  h.nbodies = darks + stars;
  h.ndim = MAXDIM;
  h.nsph = 0;
  h.ndark = darks;
  h.nstar = stars;

  FILE* f = std::fopen(path.c_str(), "wb");
  std::fwrite(&h, sizeof(h), 1, f);

  for(int i = 0; i < darks; ++i) {
    dark_particle d {};
    d.mass = (Real)(i + 1);
    d.pos[0] = (Real)(10 + i);
    d.pos[1] = (Real)(20 + i);
    d.pos[2] = (Real)(30 + i);
    d.vel[0] = (Real)(40 + i);
    d.vel[1] = (Real)(50 + i);
    d.vel[2] = (Real)(60 + i);
    d.eps = (Real)(0.5f + i);
    d.phi = 100 + i;
    std::fwrite(&d, sizeof(d), 1, f);
  }

  for(int i = 0; i < stars; ++i) {
    star_particle s {};
    s.mass = (Real)(1000 + i);
    s.pos[0] = (Real)(11 + i);
    s.pos[1] = (Real)(21 + i);
    s.pos[2] = (Real)(31 + i);
    s.vel[0] = (Real)(41 + i);
    s.vel[1] = (Real)(51 + i);
    s.vel[2] = (Real)(61 + i);
    s.eps = (Real)(0.25f + i);
    s.phi = 200 + i;
    std::fwrite(&s, sizeof(s), 1, f);
  }

  std::fclose(f);
}

} // namespace

// A dark particle's fields are mapped onto positions/velocities/ids correctly.
TEST_CASE(tipsy_reads_dark_particle_fields) {
  std::string path = temp_path("tipsy_dark.bin");
  write_dump(path, 1, 0);

  std::vector<real4> pos, vel;
  std::vector<int> ids;
  int NTotal, NFirst, NSecond, NThird;
  read_tipsy_file(pos, vel, ids, path, NTotal, NFirst, NSecond, NThird);

  CHECK_FLOAT_EQ(pos[0].w, 1.0f, 1e-6);   // mass
  CHECK_FLOAT_EQ(pos[0].x, 10.0f, 1e-6);
  CHECK_FLOAT_EQ(pos[0].y, 20.0f, 1e-6);
  CHECK_FLOAT_EQ(pos[0].z, 30.0f, 1e-6);
  CHECK_FLOAT_EQ(vel[0].x, 40.0f, 1e-6);
  CHECK_FLOAT_EQ(vel[0].y, 50.0f, 1e-6);
  CHECK_FLOAT_EQ(vel[0].z, 60.0f, 1e-6);
  CHECK_FLOAT_EQ(vel[0].w, 0.5f, 1e-6);   // eps
  CHECK_EQ(ids[0], 100);                   // phi
}

// A star particle (index >= ndark) is mapped correctly.
TEST_CASE(tipsy_reads_star_particle_fields) {
  std::string path = temp_path("tipsy_star.bin");
  write_dump(path, 0, 1);

  std::vector<real4> pos, vel;
  std::vector<int> ids;
  int NTotal, NFirst, NSecond, NThird;
  read_tipsy_file(pos, vel, ids, path, NTotal, NFirst, NSecond, NThird);

  CHECK_FLOAT_EQ(pos[0].w, 1000.0f, 1e-6);
  CHECK_FLOAT_EQ(pos[0].x, 11.0f, 1e-6);
  CHECK_FLOAT_EQ(pos[0].y, 21.0f, 1e-6);
  CHECK_FLOAT_EQ(pos[0].z, 31.0f, 1e-6);
  CHECK_FLOAT_EQ(vel[0].x, 41.0f, 1e-6);
  CHECK_FLOAT_EQ(vel[0].w, 0.25f, 1e-6);
  CHECK_EQ(ids[0], 200);
}

// Header counts are copied out: NFirst=ndark (before padding), NSecond=nstar,
// NThird=nsph.
TEST_CASE(tipsy_header_counts) {
  std::string path = temp_path("tipsy_counts.bin");
  write_dump(path, 2, 1);

  std::vector<real4> pos, vel;
  std::vector<int> ids;
  int NTotal, NFirst, NSecond, NThird;
  read_tipsy_file(pos, vel, ids, path, NTotal, NFirst, NSecond, NThird);

  CHECK_EQ(NSecond, 1);  // nstar
  CHECK_EQ(NThird, 0);   // nsph
}

// Arrays are padded up to the next multiple of 256 bodies, with padded entries
// zeroed and assigned sequential ids; NTotal reflects the padded size.
TEST_CASE(tipsy_pads_to_multiple_of_256) {
  std::string path = temp_path("tipsy_pad.bin");
  write_dump(path, 2, 1);  // 3 real bodies

  std::vector<real4> pos, vel;
  std::vector<int> ids;
  int NTotal, NFirst, NSecond, NThird;
  read_tipsy_file(pos, vel, ids, path, NTotal, NFirst, NSecond, NThird);

  CHECK_EQ(NTotal, 256);
  CHECK_EQ((int)pos.size(), 256);
  CHECK_EQ((int)vel.size(), 256);
  CHECK_EQ((int)ids.size(), 256);

  // NFirst starts at ndark (2) and is incremented once per pad body (253).
  CHECK_EQ(NFirst, 2 + (256 - 3));

  // Padded entries are zeroed and carry their array index as id.
  for(int i = 3; i < 256; ++i) {
    CHECK_FLOAT_EQ(pos[i].x, 0.0f, 1e-6);
    CHECK_FLOAT_EQ(pos[i].y, 0.0f, 1e-6);
    CHECK_FLOAT_EQ(pos[i].z, 0.0f, 1e-6);
    CHECK_FLOAT_EQ(pos[i].w, 0.0f, 1e-6);
    CHECK_FLOAT_EQ(vel[i].x, 0.0f, 1e-6);
    CHECK_FLOAT_EQ(vel[i].y, 0.0f, 1e-6);
    CHECK_FLOAT_EQ(vel[i].z, 0.0f, 1e-6);
    CHECK_EQ(ids[i], i);
  }
}

// An input already a multiple of 256 bodies is not padded further.
TEST_CASE(tipsy_no_padding_when_already_aligned) {
  std::string path = temp_path("tipsy_aligned.bin");
  write_dump(path, 256, 0);

  std::vector<real4> pos, vel;
  std::vector<int> ids;
  int NTotal, NFirst, NSecond, NThird;
  read_tipsy_file(pos, vel, ids, path, NTotal, NFirst, NSecond, NThird);

  CHECK_EQ(NTotal, 256);
  CHECK_EQ((int)pos.size(), 256);
  CHECK_EQ(NFirst, 256);
}
