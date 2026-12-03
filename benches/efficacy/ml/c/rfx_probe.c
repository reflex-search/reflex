/* The C tests probe (step 6f of .context/MULTI_LANGUAGE_PLAN.md), linked into a test
 * binary built with -finstrument-functions. The test runner (munit) and the binary's
 * main() are built without it, so the first instrumented function entered at depth 0
 * is the running test. At exit it writes to $RFX_MARKS, as offsets from the binary's
 * load address (nm's addresses in a PIE):
 *   R <test> <fn>   the test ran fn (through any call chain)
 *   S <fn> <site>   fn was called from the return address site
 * Built without -finstrument-functions itself. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NI __attribute__((no_instrument_function))

typedef struct {
  uintptr_t a, b;
} pair;

typedef struct {
  pair *v;
  size_t cap, n;
} set;

static set runs, sites;
static uintptr_t base, root;
static long depth;

NI static size_t hash(uintptr_t a, uintptr_t b) {
  uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull ^ (uint64_t)b * 0xC2B2AE3D27D4EB4Full;
  return (size_t)(h ^ (h >> 29));
}

NI static void put(set *s, uintptr_t a, uintptr_t b);

NI static void grow(set *s) {
  set t = {calloc(s->cap ? s->cap * 2 : 1 << 16, sizeof(pair)), s->cap ? s->cap * 2 : 1 << 16, 0};
  if (!t.v)
    abort();
  for (size_t i = 0; i < s->cap; i++)
    if (s->v[i].a)
      put(&t, s->v[i].a, s->v[i].b);
  free(s->v);
  *s = t;
}

NI static void put(set *s, uintptr_t a, uintptr_t b) {
  if ((s->n + 1) * 2 > s->cap)
    grow(s);
  size_t i = hash(a, b) & (s->cap - 1);
  while (s->v[i].a) {
    if (s->v[i].a == a && s->v[i].b == b)
      return;
    i = (i + 1) & (s->cap - 1);
  }
  s->v[i].a = a;
  s->v[i].b = b;
  s->n++;
}

NI void __cyg_profile_func_enter(void *fn, void *site) {
  uintptr_t f = (uintptr_t)fn;
  if (!base) {
    Dl_info i;
    if (!dladdr(fn, &i))
      abort();
    base = (uintptr_t)i.dli_fbase;
  }
  if (depth++ == 0)
    root = f;
  put(&runs, root - base + 1, f - base + 1);
  put(&sites, f - base + 1, (uintptr_t)site - base + 1);
}

NI void __cyg_profile_func_exit(void *fn, void *site) {
  (void)fn;
  (void)site;
  depth--;
}

NI static void dump(set *s, FILE *o, char k) {
  for (size_t i = 0; i < s->cap; i++)
    if (s->v[i].a)
      fprintf(o, "%c %zx %zx\n", k, (size_t)(s->v[i].a - 1), (size_t)(s->v[i].b - 1));
}

__attribute__((destructor)) NI static void rfx_dump(void) {
  const char *p = getenv("RFX_MARKS");
  if (!p)
    return;
  FILE *o = fopen(p, "a");
  if (!o)
    abort();
  dump(&runs, o, 'R');
  dump(&sites, o, 'S');
  fclose(o);
}
