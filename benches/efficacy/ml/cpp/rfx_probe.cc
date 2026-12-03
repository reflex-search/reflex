// The C++ tests probe (step 6g of .context/MULTI_LANGUAGE_PLAN.md), linked into a gtest
// binary built with -finstrument-functions (googletest itself and the toolchain's
// headers built without it). A gtest listener, appended before main() runs, names the
// running test: every instrumented function entered between its OnTestStart and
// OnTestEnd (the fixture's constructor, SetUp, the body, TearDown) ran for it. At exit
// it writes to $RFX_MARKS, as offsets from the binary's load address (nm's addresses
// in a PIE):
//   T <n> <file> <line> <suite>.<name>   test n (its TEST macro's file and line)
//   R <n> <fn>                           test n ran fn (through any call chain)
// Built without -finstrument-functions itself.
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#define NI __attribute__((no_instrument_function))

namespace {

struct Pair {
  uintptr_t a, b;
};

struct Set {
  Pair* v = nullptr;
  size_t cap = 0, n = 0;
};

Set runs;
uintptr_t base;
long current = -1;  // the running test's index, -1 between tests

struct Test {
  std::string file, name;
  int line;
};
std::vector<Test>* tests;

NI size_t Hash(uintptr_t a, uintptr_t b) {
  uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull ^ (uint64_t)b * 0xC2B2AE3D27D4EB4Full;
  return (size_t)(h ^ (h >> 29));
}

NI void Put(Set* s, uintptr_t a, uintptr_t b);

NI void Grow(Set* s) {
  size_t cap = s->cap ? s->cap * 2 : 1 << 16;
  Set t;
  t.v = (Pair*)calloc(cap, sizeof(Pair));
  t.cap = cap;
  if (!t.v) abort();
  for (size_t i = 0; i < s->cap; i++)
    if (s->v[i].a) Put(&t, s->v[i].a, s->v[i].b);
  free(s->v);
  *s = t;
}

NI void Put(Set* s, uintptr_t a, uintptr_t b) {
  if ((s->n + 1) * 2 > s->cap) Grow(s);
  size_t i = Hash(a, b) & (s->cap - 1);
  while (s->v[i].a) {
    if (s->v[i].a == a && s->v[i].b == b) return;
    i = (i + 1) & (s->cap - 1);
  }
  s->v[i].a = a;
  s->v[i].b = b;
  s->n++;
}

class Listener : public testing::EmptyTestEventListener {
 public:
  NI void OnTestStart(const testing::TestInfo& t) override {
    tests->push_back({t.file() ? t.file() : "", std::string(t.test_suite_name()) + "." + t.name(), t.line()});
    current = (long)tests->size() - 1;
  }
  NI void OnTestEnd(const testing::TestInfo&) override { current = -1; }
};

NI int Register() {
  tests = new std::vector<Test>();
  testing::UnitTest::GetInstance()->listeners().Append(new Listener);
  return 0;
}

int registered = Register();

}  // namespace

extern "C" {

NI void __cyg_profile_func_enter(void* fn, void* site) {
  (void)site;
  uintptr_t f = (uintptr_t)fn;
  if (!base) {
    Dl_info i;
    if (!dladdr(fn, &i)) abort();
    base = (uintptr_t)i.dli_fbase;
  }
  if (current >= 0) Put(&runs, (uintptr_t)current + 1, f - base + 1);
}

NI void __cyg_profile_func_exit(void* fn, void* site) {
  (void)fn;
  (void)site;
}

__attribute__((destructor)) NI void rfx_dump(void) {
  const char* p = getenv("RFX_MARKS");
  if (!p || !tests) return;
  FILE* o = fopen(p, "a");
  if (!o) abort();
  for (size_t i = 0; i < tests->size(); i++)
    fprintf(o, "T %zu %s %d %s\n", i, (*tests)[i].file.c_str(), (*tests)[i].line, (*tests)[i].name.c_str());
  for (size_t i = 0; i < runs.cap; i++)
    if (runs.v[i].a) fprintf(o, "R %zu %zx\n", (size_t)(runs.v[i].a - 1), (size_t)(runs.v[i].b - 1));
  fclose(o);
}

}  // extern "C"
