#include <acl/acl.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
struct Case { uint32_t id, op, cores, bytes, repeats; };
using Launcher = int (*)(uint32_t, uint32_t, void *, uint8_t *, uint64_t);
static void check(aclError code, const char *what) {
  if (code != ACL_SUCCESS) { fprintf(stderr, "ACL_ERROR %s code=%d\n", what, (int)code); exit(2); }
}
#define CHECK(expr) check((expr), #expr)
int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: runner kernel.so cases.tsv\n"); return 1; }
  std::ifstream input(argv[2]);
  std::vector<Case> cases;
  Case c;
  while (input >> c.id >> c.op >> c.cores >> c.bytes >> c.repeats) {
    bool aiv = c.op == 3 || c.op == 4;
    if (c.op > 5 || c.cores < 1 || c.cores > (aiv ? 64u : 32u) ||
        c.bytes < (c.op == 5 ? 2048u : 512u) || c.bytes > 65536 || c.bytes % 512 ||
        (c.op == 5 && c.bytes % 2048) || c.repeats < 1 || c.repeats > 4) return 1;
    cases.push_back(c);
  }
  if (!input.eof() || cases.empty()) return 1;
  void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) { fprintf(stderr, "DLOPEN_ERROR %s\n", dlerror()); return 2; }
  auto launch = reinterpret_cast<Launcher>(dlsym(handle, "call_kernel"));
  if (!launch) return 2;
  CHECK(aclInit(nullptr)); CHECK(aclrtSetDevice(0));
  const char *soc = aclrtGetSocName();
  if (!soc || std::strcmp(soc, "Ascend950PR_9599")) { fprintf(stderr, "WRONG_SOC %s\n", soc ? soc : "null"); return 2; }
  aclrtStream stream = nullptr;
  CHECK(aclrtCreateStream(&stream));
  const uint64_t region = 131072;
  // Separate address region for each launch and each core, including preloads.
  size_t allocation = 0;
  for (const auto &item : cases) allocation += item.cores * region;
  void *pool = nullptr;
  CHECK(aclrtMalloc(&pool, allocation, ACL_MEM_MALLOC_NORMAL_ONLY));
  std::vector<uint8_t> zero(allocation, 0);
  CHECK(aclrtMemcpy(pool, allocation, zero.data(), allocation, ACL_MEMCPY_HOST_TO_DEVICE));
  size_t case_offset = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    c = cases[i];
    printf("CASE_JSON={\"id\":%u,\"op\":%u,\"cores\":%u,\"bytes\":%u,\"repeats\":%u,\"region\":%llu,\"soc_name\":\"%s\"}\n",
           c.id,c.op,c.cores,c.bytes,c.repeats,(unsigned long long)region,soc);
    fflush(stdout);
    if (launch(c.id,c.cores,stream,(uint8_t *)pool + case_offset,region)) return 2;
    CHECK(aclrtSynchronizeStream(stream));
    printf("CASE_DONE=%u\n",c.id); fflush(stdout);
    case_offset += c.cores * region;
  }
  puts("BATCH_DONE");
  CHECK(aclrtFree(pool)); CHECK(aclrtDestroyStream(stream));
  CHECK(aclrtResetDevice(0)); CHECK(aclFinalize()); dlclose(handle);
  return 0;
}
