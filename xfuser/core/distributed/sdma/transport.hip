// ROCr SDMA transport for xDiT's Ulysses all-to-all (see transport.py), loaded with ctypes.
//
// Buffers that peers write into are allocated here with hipMalloc (flag words: uncached) and
// shared with HIP IPC handles. A peer's buffer opened from its handle is mapped for the
// local GPU only, so every copy names the local GPU on both sides.
//
// Copies are pushes: this rank's SDMA engines write its data into peers' buffers, one engine
// per peer, all peers at once. Behind a peer's copies, a 4-byte copy on the same engine sets
// this rank's flag word at that peer (one word per sender, so no two engines write the same
// word): an engine runs its copies in order, and the flag lands after the data. A send's first
// copy to each peer waits for a trigger signal that a one-thread kernel releases on the compute
// stream, and holds the engine's other copies of that send behind it, so no copy reads data
// the stream has not written.
//
// A call's copies are described once, as a plan: for each peer, a list of (source offset,
// destination address, bytes) and the flag word to set after them. A plan is issued with the
// source base of that call, so the per-call host work is one loop in C. Each copy takes the next
// completion signal of the call's slot, so the slot always knows how many its call used.
//
// That is a plan issued from the host (sx_plan_issue). A kernel can issue it instead
// (sx_plan_launch): on the compute stream, one thread per peer (one wave for a plan of many
// copies), it writes the copy packets, and a fence packet that sets the flag word, into an SDMA
// queue of this process's own on the peer's engine (sx_rings_create) and rings its doorbell. The
// host queues nothing, so a captured graph replays the send. Built only where the KFD thunk is at
// hand as a static library (XDIT_SDMA_THUNK, see build.py): ROCr keeps its own to itself.
//
// The compute stream waits for flags with sx_wait_flags, a one-thread kernel whose wait is
// bounded: a flag that never lands is recorded (sx_peek_error / sx_take_error), and the stream
// either moves on or stays held for the host to abort the process (sx_peek_held). The kernel
// resets the flags it waited for, so the next use of the same words needs no separate clear.
//
// Functions return 0 on success and a negative code otherwise.
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#ifndef XDIT_SDMA_THUNK
#define XDIT_SDMA_THUNK 0
#endif
#if XDIT_SDMA_THUNK
#include <hsakmt/hsakmt.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

// A bounded flag wait that ran out of time, written by sx_wait_flags into host-visible memory.
struct SxError {
  unsigned long long count;    // waits that timed out since the last sx_take_error
  unsigned long long missing;  // first one: bit i set if flag word i never read 1
  int tag;                     // first one: caller's tag (which wait) and call id
  int call;
  unsigned long long held;          // waits that timed out and hold their stream now
  unsigned long long held_missing;  // as missing, tag and call, for a wait that holds its stream
  int held_tag;
  int held_call;
};

namespace {

struct Gpu {
  hsa_agent_t agent;
  int pci;  // pci_address()
};

constexpr int kTriggers = 32;  // per slot

struct Slot {
  hsa_signal_t trigger[kTriggers];
  volatile hsa_signal_value_t* trigger_value[kTriggers];
  std::vector<hsa_signal_t> data;  // one per data copy of a call
  std::vector<hsa_signal_t> flag;  // one per flag copy of a call
  // Signals the slot's current (or last) call has taken: sx_plan_issue takes the next ones, and
  // the next sx_arm of the slot waits for exactly these.
  int used_data = 0;
  int used_flags = 0;
};

std::vector<Gpu> g_gpus;
std::vector<Slot> g_slots;
hsa_agent_t g_local;
SxError* g_error = nullptr;  // host-mapped
int* g_scratch = nullptr;    // device word that a dropped flag write goes to
int g_drop_call = -1, g_drop_issue = -1, g_drop_index = -1;
int g_calls = 0, g_issues = 0;  // calls armed so far; plans issued in the current call
unsigned long long g_ticks_per_s = 0;

// A GPU's PCI domain, bus and device as one int. The bus alone does not name a GPU: some virtual
// machines put every GPU on bus 0 of its own domain.
int pci_address(uint32_t domain, uint32_t bus, uint32_t device) {
  return (int)((domain & 0xffff) << 13 | (bus & 0xff) << 5 | (device & 0x1f));
}

hsa_status_t collect(hsa_agent_t agent, void*) {
  hsa_device_type_t type;
  hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (type == HSA_DEVICE_TYPE_GPU) {
    uint32_t bdf = 0, domain = 0;
    hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
    hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain);
    g_gpus.push_back({agent, pci_address(domain, bdf >> 8, bdf >> 3)});
  }
  return HSA_STATUS_SUCCESS;
}

// Agents are found by PCI address: HIP's device numbering depends on the visible-device
// variables, ROCr's agent list does not.
int agent_of_pci(int pci, hsa_agent_t* out) {
  for (const Gpu& g : g_gpus)
    if (g.pci == pci) {
      *out = g.agent;
      return 0;
    }
  return -2;
}

int agent_of(int hip_dev, hsa_agent_t* out) {
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, hip_dev) != hipSuccess) return -1;
  return agent_of_pci(pci_address(prop.pciDomainID, prop.pciBusID, prop.pciDeviceID), out);
}

// Waits until `s` drops below 1 (its copy finished); false after kWaitSeconds, so a copy
// that never runs fails the call instead of hanging it.
constexpr double kWaitSeconds = 60.0;

bool wait_done(hsa_signal_t s) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(kWaitSeconds);
  while (hsa_signal_load_scacquire(s) >= 1) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, 1000000, HSA_WAIT_STATE_ACTIVE);
  }
  return true;
}

int lowest(uint32_t mask) {
  for (int e = 0; e < 32; ++e)
    if (mask >> e & 1) return e;
  return -1;
}

// The engine of `mask` that the fewest of engines[0..n-1] use, or -1.
int least_used(uint32_t mask, const int* engines, int n) {
  int best = -1, best_count = 0;
  for (int e = 0; e < 32; ++e) {
    if (!(mask >> e & 1)) continue;
    int count = 0;
    for (int i = 0; i < n; ++i) count += engines[i] == e;
    if (best < 0 || count < best_count) best = e, best_count = count;
  }
  return best;
}

// The engines a kernel may issue on: a doorbell written by a kernel does not reach every
// queue slot of an odd-numbered engine.
constexpr uint32_t kKernelEngines = 0x55555555;

__global__ void release_trigger(hsa_signal_value_t* value) {
  __hip_atomic_store(value, (hsa_signal_value_t)0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Waits until all `count` words at `words` but word `skip` (the waiter's own, which no engine
// writes) read 1 (acquire, system scope), then sets them back to 0; the same for the
// `more_count` words at `more`, if any, which report as `more_tag`. Once `budget` wall-clock
// ticks have passed it records which words were missing; then it returns, or with `block` keeps
// waiting, holding the stream so no work after it runs on data that never came (the host's
// watchdog aborts the process). A wait that holds its stream counts in `err->held` until its
// flags land.
__global__ void wait_flags(int* words, int count, int skip, unsigned long long budget, SxError* err, int tag,
                           int call, int block, int* more, int more_count, int more_tag) {
  unsigned long long start = wall_clock64();
  bool recorded = false;
  while (true) {
    unsigned long long missing = 0, more_missing = 0;
    for (int i = 0; i < count; ++i)
      if (i != skip && __hip_atomic_load(words + i, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 1)
        missing |= 1ull << i;
    for (int i = 0; i < more_count; ++i)
      if (__hip_atomic_load(more + i, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 1) more_missing |= 1ull << i;
    if (!missing && !more_missing) break;
    if (!recorded && wall_clock64() - start > budget) {
      if (__hip_atomic_fetch_add(&err->count, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
        err->missing = missing ? missing : more_missing;
        err->tag = missing ? tag : more_tag;
        err->call = call;
      }
      __threadfence_system();
      if (!block) break;
      recorded = true;
      // Details for the report of the watchdog, if no other wait holds its stream now.
      if (__hip_atomic_load(&err->held, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
        err->held_missing = missing ? missing : more_missing;
        err->held_tag = missing ? tag : more_tag;
        err->held_call = call;
        __threadfence_system();
      }
      __hip_atomic_fetch_add(&err->held, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __builtin_amdgcn_s_sleep(2);
  }
  if (recorded) __hip_atomic_fetch_add(&err->held, ~0ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  for (int i = 0; i < count; ++i) __hip_atomic_store(words + i, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  for (int i = 0; i < more_count; ++i) __hip_atomic_store(more + i, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  __threadfence_system();
}

// Launched once at init: fails to launch if the library has no code object for this GPU.
__global__ void probe(int* word) { *word = 0; }

// Grows `v` to `n` signals, all at value 0; false if ROCr cannot create one.
bool grow(std::vector<hsa_signal_t>& v, int n) {
  while ((int)v.size() < n) {
    hsa_signal_t s;
    if (hsa_signal_create(0, 0, nullptr, &s) != HSA_STATUS_SUCCESS) return false;
    v.push_back(s);
  }
  return true;
}

#if XDIT_SDMA_THUNK

constexpr uint32_t kRingBytes = 1u << 20;    // a power of two
constexpr uint64_t kPacketBytes = 0x3fffe0;  // the most one linear-copy packet moves
constexpr uint32_t kOpCopy = 1, kOpFence = 5;
constexpr int kMaxEngines = 32;

// An SDMA queue of this process's own, as the issuing kernel takes it. Indices count bytes
// and never wrap. `state` is three uncached device words: the index reserved up to, the
// index handed to the engine up to, and a lower bound of the engine's read index.
struct Ring {
  uint32_t* words;
  uint64_t* wptr;
  uint64_t* rptr;
  uint64_t* doorbell;
  uint64_t* state;
};

struct IssueCopy {
  uint64_t src_offset, dst, bytes;
};

struct IssuePeer {
  Ring ring;
  uint64_t flag;          // the flag word a fence sets behind the copies; 0: none
  uint32_t first, count;  // its copies in the plan's IssueCopy list
  uint32_t packets;       // the packets they take: a copy is cut into packets of kPacketBytes
  uint32_t unused;
};
// For a plan of many copies, issue_many, the list holds a packet an entry: peer i's are the first
// `packets` of the `stride` entries from i * stride on.

Ring g_rings[kMaxEngines] = {};  // by engine; no ring where `words` is null
bool g_thunk = false;
uint32_t g_node = 0;

// Plan templates live in GPU memory that the host maps, as the rings do: the host writes one
// with no HIP call (HIP refuses to allocate or copy while a CUDA graph is being captured),
// and the issuing kernel reads it without crossing to the host. The memory comes in chunks
// that are never freed (the first is taken with the rings, outside any capture); a freed
// template's block serves the next one of its size.
constexpr size_t kTemplateChunk = 1u << 20;
char* g_chunk = nullptr;
size_t g_chunk_left = 0;
std::multimap<size_t, void*> g_template_free;

bool template_chunk(size_t bytes) {
  size_t chunk = std::max(kTemplateChunk, (bytes + 4095) & ~(size_t)4095);
  HsaMemFlags flags;
  memset(&flags, 0, sizeof(flags));
  flags.ui32.NonPaged = 1;
  flags.ui32.HostAccess = 1;
  flags.ui32.PageSize = HSA_PAGE_SIZE_4KB;
  flags.ui32.NoNUMABind = 1;
  flags.ui32.Uncached = 1;
  void* p = nullptr;
  if (hsaKmtAllocMemory(g_node, chunk, flags, &p) != HSAKMT_STATUS_SUCCESS) return false;
  if (hsaKmtMapMemoryToGPU(p, chunk, nullptr) != HSAKMT_STATUS_SUCCESS) {
    hsaKmtFreeMemory(p, chunk);
    return false;
  }
  g_chunk = (char*)p;
  g_chunk_left = chunk;
  return true;
}

void* template_take(size_t bytes) {
  bytes = (bytes + 63) & ~(size_t)63;
  auto reuse = g_template_free.find(bytes);
  if (reuse != g_template_free.end()) {
    void* p = reuse->second;
    g_template_free.erase(reuse);
    return p;
  }
  if (bytes > g_chunk_left && !template_chunk(bytes)) return nullptr;
  void* p = g_chunk;
  g_chunk += bytes;
  g_chunk_left -= bytes;
  return p;
}

void template_give(void* p, size_t bytes) { g_template_free.emplace((bytes + 63) & ~(size_t)63, p); }

__device__ inline void ring_set(const Ring& r, uint64_t at, uint32_t word) {
  __hip_atomic_store(r.words + ((at & (kRingBytes - 1)) >> 2), word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ inline void ring_put(const Ring& r, uint64_t& at, uint32_t word) {
  ring_set(r, at, word);
  at += 4;
}

// Issues a plan from the compute stream, a block of one thread per peer, so the peers are
// issued side by side and no wave holds two threads that wait on different rings. A block
// reserves room in its peer's ring, writes the copy packets and the fence that sets the
// peer's flag word, and hands them to the engine once every earlier reservation on that
// ring has been (blocks of peers that share an engine, and kernels on other streams, issue
// on the same ring). The stores that hand them over release at system scope, as
// release_trigger does, so the engine reads what the stream wrote before this kernel.
// `drop` is the peer index whose flag goes to `scratch` instead (test hook), or -1. With
// `own`, a block also sets this rank's word own[its peer] behind its commands: the engine
// gets there once it has read all this rank sent to the peer.
__global__ void issue_plan(const IssuePeer* peers, const IssueCopy* copies, uint64_t src_base, int drop,
                           uint64_t scratch, uint64_t own) {
  const int i = blockIdx.x;
  const IssuePeer p = peers[i];
  const uint64_t flag = i == drop ? scratch : p.flag;
  const uint64_t own_flag = own ? own + 4ull * i : 0;
  const uint64_t need = 28ull * p.packets + (flag ? 16 : 0) + (own_flag ? 16 : 0);
  if (need == 0) return;
  // Packets never straddle the ring's end: zero words, which the engine skips, pad up to it.
  uint64_t base = __hip_atomic_load(p.ring.state, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  uint64_t pad, end;
  do {
    uint64_t offset = base & (kRingBytes - 1);
    pad = offset + need > kRingBytes ? kRingBytes - offset : 0;
    end = base + pad + need;
  } while (!__hip_atomic_compare_exchange_strong(p.ring.state, &base, end, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_SYSTEM));
  // The engine must have read what this overwrites, and has unless it is a ring behind.
  if (end - __hip_atomic_load(p.ring.state + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) >= kRingBytes) {
    uint64_t read;
    while (end - (read = __hip_atomic_load(p.ring.rptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) >= kRingBytes)
      __builtin_amdgcn_s_sleep(2);
    __hip_atomic_store(p.ring.state + 2, read, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  uint64_t at = base;
  for (uint64_t b = 0; b < pad; b += 4) ring_put(p.ring, at, 0);
  for (uint32_t c = 0; c < p.count; ++c) {
    const IssueCopy copy = copies[p.first + c];
    for (uint64_t done = 0; done < copy.bytes; done += kPacketBytes) {
      const uint64_t src = src_base + copy.src_offset + done, dst = copy.dst + done;
      const uint64_t bytes = copy.bytes - done < kPacketBytes ? copy.bytes - done : kPacketBytes;
      ring_put(p.ring, at, kOpCopy);  // sub-op 0: linear
      ring_put(p.ring, at, (uint32_t)(bytes - 1));
      ring_put(p.ring, at, 0);
      ring_put(p.ring, at, (uint32_t)src);
      ring_put(p.ring, at, (uint32_t)(src >> 32));
      ring_put(p.ring, at, (uint32_t)dst);
      ring_put(p.ring, at, (uint32_t)(dst >> 32));
    }
  }
  if (flag) {
    ring_put(p.ring, at, kOpFence);
    ring_put(p.ring, at, (uint32_t)flag);
    ring_put(p.ring, at, (uint32_t)(flag >> 32));
    ring_put(p.ring, at, 1);
  }
  if (own_flag) {
    ring_put(p.ring, at, kOpFence);
    ring_put(p.ring, at, (uint32_t)own_flag);
    ring_put(p.ring, at, (uint32_t)(own_flag >> 32));
    ring_put(p.ring, at, 1);
  }
  while (__hip_atomic_load(p.ring.state + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != base)
    __builtin_amdgcn_s_sleep(1);
  __hip_atomic_store(p.ring.wptr, end, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  __hip_atomic_store(p.ring.doorbell, end, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  __hip_atomic_store(p.ring.state + 1, end, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// A fence packet that writes 1 to `address`.
__device__ inline void ring_set_fence(const Ring& r, uint64_t at, uint64_t address) {
  ring_set(r, at, kOpFence);
  ring_set(r, at + 4, (uint32_t)address);
  ring_set(r, at + 8, (uint32_t)(address >> 32));
  ring_set(r, at + 12, 1);
}

// The first lane's `v`, for every lane of the wave.
__device__ inline uint64_t from_first_lane(uint64_t v) {
  return (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)(v >> 32)) << 32 |
         (uint32_t)__builtin_amdgcn_readfirstlane((int)v);
}

// issue_plan for a plan of many copies, whose reads of the plan, uncached memory, one after the
// other would be most of its time. A block is one wave (64 lanes on every GPU this is built for):
// lane c reads packet c of its peer and writes its command, all lanes at once. What does not depend
// on each other is read together: the peer and its packets, and the three words of the ring's
// state. The first lane reserves the room, writes the fences and hands the commands over, as
// issue_plan does; the release waits for the wave's stores, so also for the other lanes' commands.
// For a few copies issue_plan is the faster one.
constexpr int kLanes = 64;

__launch_bounds__(kLanes) __global__ void issue_many(const IssuePeer* peers, const IssueCopy* packets,
                                                     uint32_t stride, uint64_t src_base, int drop, uint64_t scratch,
                                                     uint64_t own) {
  const int i = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  const IssueCopy* mine = packets + (uint64_t)stride * i;
  IssueCopy copy = {0, 0, 0};
  if (lane < stride) copy = mine[lane];
  const IssuePeer p = peers[i];
  const uint64_t flag = i == drop ? scratch : p.flag;
  const uint64_t own_flag = own ? own + 4ull * i : 0;
  const uint64_t need = 28ull * p.packets + (flag ? 16 : 0) + (own_flag ? 16 : 0);
  if (need == 0) return;
  uint64_t base = 0, pad = 0, handed = 0;
  if (lane == 0) {
    base = __hip_atomic_load(p.ring.state, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    // An older value of either is safe: the read index only grows, and the index handed over
    // is this block's base once every earlier block is through, and stays so until this one is.
    handed = __hip_atomic_load(p.ring.state + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t bound = __hip_atomic_load(p.ring.state + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    uint64_t end;
    do {
      uint64_t offset = base & (kRingBytes - 1);
      pad = offset + need > kRingBytes ? kRingBytes - offset : 0;
      end = base + pad + need;
    } while (!__hip_atomic_compare_exchange_strong(p.ring.state, &base, end, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_SYSTEM));
    // The engine must have read what this overwrites, and has unless it is a ring behind.
    if (end - bound >= kRingBytes) {
      uint64_t read;
      while (end - (read = __hip_atomic_load(p.ring.rptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) >= kRingBytes)
        __builtin_amdgcn_s_sleep(2);
      __hip_atomic_store(p.ring.state + 2, read, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
  base = from_first_lane(base);
  pad = from_first_lane(pad);
  for (uint64_t b = 4ull * lane; b < pad; b += 4ull * kLanes) ring_set(p.ring, base + b, 0);
  const uint64_t start = base + pad;
  for (uint64_t c = lane; c < p.packets; c += kLanes) {
    if (c >= kLanes) copy = mine[c];
    const uint64_t src = src_base + copy.src_offset, at = start + 28ull * c;
    ring_set(p.ring, at, kOpCopy);  // sub-op 0: linear
    ring_set(p.ring, at + 4, (uint32_t)(copy.bytes - 1));
    ring_set(p.ring, at + 8, 0);
    ring_set(p.ring, at + 12, (uint32_t)src);
    ring_set(p.ring, at + 16, (uint32_t)(src >> 32));
    ring_set(p.ring, at + 20, (uint32_t)copy.dst);
    ring_set(p.ring, at + 24, (uint32_t)(copy.dst >> 32));
  }
  const uint64_t fences = start + 28ull * p.packets;
  if (lane == 0) {
    if (flag) ring_set_fence(p.ring, fences, flag);
    if (own_flag) ring_set_fence(p.ring, fences + (flag ? 16 : 0), own_flag);
  }
  __syncthreads();
  if (lane == 0) {
    const uint64_t end = start + need;
    while (handed != base) {
      __builtin_amdgcn_s_sleep(1);
      handed = __hip_atomic_load(p.ring.state + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __hip_atomic_store(p.ring.wptr, end, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(p.ring.doorbell, end, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(p.ring.state + 1, end, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

// Opens the KFD thunk linked into this library and finds the local GPU's node in it.
int thunk_init() {
  if (g_thunk) return 0;
  HSAKMT_STATUS st = hsaKmtOpenKFD();
  if (st != HSAKMT_STATUS_SUCCESS && st != HSAKMT_STATUS_KERNEL_ALREADY_OPENED) return -21;
  HsaSystemProperties system;
  memset(&system, 0, sizeof(system));
  if (hsaKmtAcquireSystemProperties(&system) != HSAKMT_STATUS_SUCCESS) return -22;
  uint32_t node = 0, bdf = 0, domain = 0;
  if (hsa_agent_get_info(g_local, HSA_AGENT_INFO_NODE, &node) != HSA_STATUS_SUCCESS) return -23;
  if (hsa_agent_get_info(g_local, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf) != HSA_STATUS_SUCCESS ||
      hsa_agent_get_info(g_local, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain) != HSA_STATUS_SUCCESS) return -23;
  HsaNodeProperties properties;
  memset(&properties, 0, sizeof(properties));
  // This thunk and ROCr's must number the nodes alike.
  if (hsaKmtGetNodeProperties(node, &properties) != HSAKMT_STATUS_SUCCESS ||
      properties.LocationId != bdf || properties.Domain != domain) return -23;
  g_node = node;
  g_thunk = true;
  return 0;
}

// The ring on `engine`, created on first use: GPU memory that the host maps at the same
// address, as the engine's queue; zero words are commands the engine skips.
int ring_create(int engine) {
  if (g_rings[engine].words != nullptr) return 0;
  HsaMemFlags flags;
  memset(&flags, 0, sizeof(flags));
  flags.ui32.NonPaged = 1;
  flags.ui32.HostAccess = 1;
  flags.ui32.PageSize = HSA_PAGE_SIZE_4KB;
  flags.ui32.NoNUMABind = 1;
  flags.ui32.ExecuteAccess = 1;
  flags.ui32.Uncached = 1;
  void* words = nullptr;
  if (hsaKmtAllocMemory(g_node, kRingBytes, flags, &words) != HSAKMT_STATUS_SUCCESS) return -24;
  if (hsaKmtMapMemoryToGPU(words, kRingBytes, nullptr) != HSAKMT_STATUS_SUCCESS) {
    hsaKmtFreeMemory(words, kRingBytes);
    return -25;
  }
  memset(words, 0, kRingBytes);
  HsaQueueResource queue;
  memset(&queue, 0, sizeof(queue));
  uint64_t* state = nullptr;
  int rc = 0;
  if (hsaKmtCreateQueueExt(g_node, HSA_QUEUE_SDMA_BY_ENG_ID, 100, HSA_QUEUE_PRIORITY_NORMAL, engine, words,
                           kRingBytes, nullptr, &queue) != HSAKMT_STATUS_SUCCESS) {
    rc = -26;
  } else {
    uint64_t start[3] = {*queue.Queue_write_ptr_aql, *queue.Queue_write_ptr_aql, *queue.Queue_read_ptr_aql};
    if (hipExtMallocWithFlags((void**)&state, 4096, hipDeviceMallocUncached) != hipSuccess ||
        hipMemcpy(state, start, sizeof(start), hipMemcpyHostToDevice) != hipSuccess) {
      hsaKmtDestroyQueue(queue.QueueId);
      rc = -27;
    }
  }
  if (rc) {
    if (state != nullptr) (void)hipFree(state);
    hsaKmtUnmapMemoryToGPU(words);
    hsaKmtFreeMemory(words, kRingBytes);
    return rc;
  }
  g_rings[engine] = Ring{(uint32_t*)words, queue.Queue_write_ptr_aql, queue.Queue_read_ptr_aql,
                         queue.Queue_DoorBell_aql, state};
  return 0;
}

#endif  // XDIT_SDMA_THUNK

}  // namespace

extern "C" {

// `slots` calls may be in flight at once; a slot is reused only after its copies finished.
// Each slot starts with `max_copies` signals of each kind and grows when a call needs more.
int sx_init(int local_dev, int max_copies, int slots) {
  if (!g_slots.empty()) return 0;
  if (hsa_init() != HSA_STATUS_SUCCESS) return -1;
  if (hsa_iterate_agents(collect, nullptr) != HSA_STATUS_SUCCESS) return -2;
  if (agent_of(local_dev, &g_local)) return -3;
  if (hipHostMalloc((void**)&g_error, sizeof(SxError), hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess)
    return -8;
  *g_error = SxError{};
  if (hipMalloc((void**)&g_scratch, 64) != hipSuccess) return -9;
  hipLaunchKernelGGL(probe, dim3(1), dim3(1), 0, 0, g_scratch);
  if (hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) return -11;  // no code for this GPU
  int khz = 0;
  if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, local_dev) != hipSuccess || khz <= 0) return -10;
  g_ticks_per_s = (unsigned long long)khz * 1000ull;
  g_slots.resize(slots);
  for (Slot& s : g_slots) {
    // Triggers are written by a kernel, so their values must be addressable: GPU-only signals.
    for (int k = 0; k < kTriggers; ++k) {
      if (hsa_amd_signal_create(0, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &s.trigger[k]) != HSA_STATUS_SUCCESS)
        return -4;
      if (hsa_amd_signal_value_pointer(s.trigger[k], &s.trigger_value[k]) != HSA_STATUS_SUCCESS) return -5;
    }
    if (!grow(s.data, max_copies) || !grow(s.flag, max_copies)) return -6;
  }
  return 0;
}

// One SDMA engine (bit index) per peer, in engines[0..n-1]: ROCr's preferred engine for the
// link the data crosses (from `local_dev` to the peer when pushing, into `local_dev` from the
// peer when pulling); a peer whose preferred engine is taken gets the lowest available engine
// no peer prefers (then any free one). Peers are named by PCI address (sx_pci_of). With `kernel`,
// for sends a kernel issues: only the engines it may issue on, and where they run out, peers
// share an engine, whose copies then run one after the other.
int sx_engine_plan(int local_dev, const int* peer_pci, int n, int push, int kernel, int* engines) {
  hsa_agent_t local, peer;
  if (agent_of(local_dev, &local)) return -1;
  std::vector<uint32_t> avail(n), preferred(n, 0);
  for (int i = 0; i < n; ++i) {
    if (agent_of_pci(peer_pci[i], &peer)) return -2;
    hsa_agent_t dst = push ? peer : local, src = push ? local : peer;
    if (hsa_amd_memory_copy_engine_status(dst, src, &avail[i]) != HSA_STATUS_SUCCESS) return -3;
    if (kernel) avail[i] &= kKernelEngines;
    uint32_t mask = 0;
    if (hsa_amd_memory_get_preferred_copy_engine(dst, src, &mask) == HSA_STATUS_SUCCESS) preferred[i] = mask;
  }
  uint32_t used = 0, wanted = 0;
  for (int i = 0; i < n; ++i) {
    engines[i] = lowest(preferred[i] & avail[i]);
    if (engines[i] >= 0) wanted |= 1u << engines[i];
  }
  for (int i = 0; i < n; ++i) {
    uint32_t bit = engines[i] >= 0 ? 1u << engines[i] : 0;
    if (bit && !(used & bit)) {
      used |= bit;
      continue;
    }
    engines[i] = -1;
  }
  for (int i = 0; i < n; ++i) {
    if (engines[i] >= 0) continue;
    int e = lowest(avail[i] & ~used & ~wanted);
    if (e < 0) e = lowest(avail[i] & ~used);
    if (e < 0 && kernel) e = least_used(avail[i], engines, n);
    if (e < 0) return -4;
    engines[i] = e;
    used |= 1u << e;
  }
  return 0;
}

int sx_pci_of(int hip_dev) {
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, hip_dev) != hipSuccess) return -1;
  return pci_address(prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
}

// Device memory for peers to write into: hipMalloc, or `uncached` (flag words, which a kernel
// polls). Sizes are rounded up to 2 MiB: a smaller uncached allocation that is not a whole
// number of pages cannot be exported with hipIpcGetMemHandle.
int sx_malloc(uint64_t bytes, int uncached, uint64_t* out) {
  constexpr uint64_t kGranule = 2ull << 20;
  bytes = (bytes + kGranule - 1) / kGranule * kGranule;
  void* p = nullptr;
  hipError_t e = uncached ? hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached) : hipMalloc(&p, bytes);
  if (e != hipSuccess) return -1;
  *out = (uint64_t)p;
  return 0;
}

int sx_free(uint64_t ptr) { return hipFree((void*)ptr) == hipSuccess ? 0 : -1; }

int sx_memset(uint64_t ptr, int value, uint64_t bytes) {
  if (hipMemset((void*)ptr, value, bytes) != hipSuccess) return -1;
  return hipDeviceSynchronize() == hipSuccess ? 0 : -2;
}

int sx_ipc_handle_size() { return (int)sizeof(hipIpcMemHandle_t); }

// The IPC handle of an sx_malloc buffer, written to `out` (sx_ipc_handle_size bytes).
int sx_ipc_get(uint64_t ptr, void* out) {
  hipIpcMemHandle_t h;
  if (hipIpcGetMemHandle(&h, (void*)ptr) != hipSuccess) return -1;
  memcpy(out, &h, sizeof(h));
  return 0;
}

// Maps a peer's buffer from its IPC handle for this GPU.
int sx_ipc_open(const void* handle, uint64_t* out) {
  hipIpcMemHandle_t h;
  memcpy(&h, handle, sizeof(h));
  void* p = nullptr;
  if (hipIpcOpenMemHandle(&p, h, hipIpcMemLazyEnablePeerAccess) != hipSuccess) return -1;
  *out = (uint64_t)p;
  return 0;
}

int sx_ipc_close(uint64_t ptr) { return hipIpcCloseMemHandle((void*)ptr) == hipSuccess ? 0 : -1; }

// Arms `slot` for a call: waits for the copies of its previous use to finish (the signals that
// call took) and sets its triggers to 1. The call's copies take their signals as they are issued
// (sx_plan_issue), so the caller gives no counts. Call before sx_release and sx_plan_issue.
int sx_arm(int slot) {
  Slot& s = g_slots[slot];
  for (int i = 0; i < s.used_data; ++i)
    if (!wait_done(s.data[i])) return -1000 - i;  // data copy i never landed
  for (int i = 0; i < s.used_flags; ++i)
    if (!wait_done(s.flag[i])) return -2000 - i;  // flag copy i never landed
  for (int k = 0; k < kTriggers; ++k) hsa_signal_store_relaxed(s.trigger[k], 1);
  s.used_data = 0;
  s.used_flags = 0;
  ++g_calls;
  g_issues = 0;
  return 0;
}

// Enqueues the release of `slot`'s trigger `k` on `stream`: copies gated on it start once the
// stream reaches this point.
int sx_release(int slot, int k, hipStream_t stream) {
  if (k < 0 || k >= kTriggers) return -2;
  hipLaunchKernelGGL(release_trigger, dim3(1), dim3(1), 0, stream,
                     const_cast<hsa_signal_value_t*>(g_slots[slot].trigger_value[k]));
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

}  // extern "C"

namespace {

// The flag write of issue `issue` of the current call to peer index `i`, unless the test hook
// diverts it to a scratch word, as if it were lost.
void* flag_target(uint64_t flag, int issue, int i) {
  if (g_calls - 1 == g_drop_call && issue == g_drop_issue && i == g_drop_index) {
    g_drop_call = g_drop_issue = g_drop_index = -1;
    return g_scratch;
  }
  return (void*)flag;
}

// Queues `bytes` from `src` to `dst` on `engine`. A `gated` copy starts once trigger k of `s` is
// released: ROCr puts a poll of the trigger in front of it, which the engine pays per copy.
hsa_status_t queue_copy(Slot& s, int k, void* dst, const void* src, uint64_t bytes, hsa_signal_t done, int engine,
                        bool gated) {
  return hsa_amd_memory_async_copy_on_engine(dst, g_local, src, g_local, bytes, gated ? 1 : 0,
                                             gated ? &s.trigger[k] : nullptr, done,
                                             (hsa_amd_sdma_engine_id_t)(1u << engine), true);
}

struct PlanCopy {
  uint64_t src_offset, dst, bytes;
};

struct Plan {
  bool live = false;
  std::vector<int> engines;                  // per peer
  std::vector<std::vector<PlanCopy>> peers;  // per peer, in issue order
  std::vector<uint64_t> flags;               // per peer: the flag word set behind its copies; none if empty
  int copies = 0;
  bool many = false;      // issued by issue_many, not issue_plan
  uint32_t stride = 0;    // issue_many's
  void* issue = nullptr;  // GPU memory: an IssuePeer per peer, then the IssueCopy list; null if host-issued
  size_t issue_bytes = 0;
};

std::vector<Plan> g_plans;

#if XDIT_SDMA_THUNK
// Writes the plan as the issuing kernel reads it, if every engine of the plan has a ring.
int plan_template(Plan& plan) {
  std::vector<IssuePeer> peers;
  std::vector<IssueCopy> copies;
  if (plan.many)
    for (const std::vector<PlanCopy>& peer : plan.peers) {
      uint64_t packets = 0;
      for (const PlanCopy& copy : peer) packets += (copy.bytes + kPacketBytes - 1) / kPacketBytes;
      plan.stride = std::max(plan.stride, (uint32_t)packets);
    }
  for (size_t i = 0; i < plan.peers.size(); ++i) {
    int engine = plan.engines[i];
    if (engine < 0 || engine >= kMaxEngines || g_rings[engine].words == nullptr) return 0;
    uint32_t first = (uint32_t)copies.size(), packets = 0;
    for (const PlanCopy& copy : plan.peers[i]) {
      const uint64_t entry = plan.many ? kPacketBytes : copy.bytes;
      for (uint64_t done = 0; done < copy.bytes; done += entry)
        copies.push_back({copy.src_offset + done, copy.dst + done, std::min(copy.bytes - done, entry)});
      packets += (uint32_t)((copy.bytes + kPacketBytes - 1) / kPacketBytes);
    }
    if (plan.many) copies.resize((i + 1) * plan.stride, IssueCopy{0, 0, 0});
    uint64_t flag = plan.flags.empty() ? 0 : plan.flags[i];
    peers.push_back({g_rings[engine], flag, first, (uint32_t)copies.size() - first, packets, 0});
  }
  size_t head = peers.size() * sizeof(IssuePeer), tail = copies.size() * sizeof(IssueCopy);
  void* p = template_take(head + tail);
  if (p == nullptr) return -4;
  memcpy(p, peers.data(), head);
  if (tail) memcpy((char*)p + head, copies.data(), tail);
  __sync_synchronize();  // the host's writes to mapped GPU memory may still be buffered
  plan.issue = p;
  plan.issue_bytes = head + tail;
  return 0;
}
#endif

}  // namespace

extern "C" {

// Registers a plan for `n` peers: peer i's copies are the next counts[i] entries of
// src_offsets / dsts / bytes, on SDMA engine engines[i], followed on that engine by a 4-byte
// flag write to flag_dsts[i]. With flag_dsts null the plan writes no flags: its copies are
// covered by a later plan's flag on the same engines. `many`: a kernel issues it with
// issue_many. Returns the plan id (>= 0), or a negative code.
int sx_plan_create(int n, const int* engines, const int* counts, const uint64_t* src_offsets, const uint64_t* dsts,
                   const uint64_t* bytes, const uint64_t* flag_dsts, int many) {
  Plan plan;
  plan.live = true;
  plan.many = many != 0;
  int c = 0;
  for (int i = 0; i < n; ++i) {
    if (counts[i] < 0) return -1;
    plan.engines.push_back(engines[i]);
    if (flag_dsts != nullptr) plan.flags.push_back(flag_dsts[i]);
    std::vector<PlanCopy> copies;
    for (int j = 0; j < counts[i]; ++j, ++c) copies.push_back({src_offsets[c], dsts[c], bytes[c]});
    plan.peers.push_back(std::move(copies));
  }
  plan.copies = c;
#if XDIT_SDMA_THUNK
  if (int rc = plan_template(plan)) return rc;
#endif
  for (size_t id = 0; id < g_plans.size(); ++id)
    if (!g_plans[id].live) {
      g_plans[id] = std::move(plan);
      return (int)id;
    }
  g_plans.push_back(std::move(plan));
  return (int)g_plans.size() - 1;
}

int sx_plan_free(int id) {
  if (id < 0 || id >= (int)g_plans.size()) return -1;
#if XDIT_SDMA_THUNK
  if (g_plans[id].issue != nullptr) template_give(g_plans[id].issue, g_plans[id].issue_bytes);
#endif
  g_plans[id] = Plan{};
  return 0;
}

// Issues plan `id` on `slot`, its sources at src_base + their offsets, once trigger `k` is
// released. Each data copy, and each peer's flag write (the 4 bytes at `flag_src`), takes the
// slot's next signal, set to 1 here: the slot counts what its call used, for its next sx_arm.
// Only a peer's first copy waits for the trigger: its engine runs the others behind it.
int sx_plan_issue(int slot, int k, int id, uint64_t src_base, uint64_t flag_src) {
  if (id < 0 || id >= (int)g_plans.size() || !g_plans[id].live) return -2;
  const Plan& plan = g_plans[id];
  Slot& s = g_slots[slot];
  int n = (int)plan.peers.size(), n_flags = (int)plan.flags.size();
  if (k < 0 || k >= kTriggers) return -1;
  // A call larger than any before on this slot grows it; signals are created at 0, idle.
  if (!grow(s.data, s.used_data + plan.copies) || !grow(s.flag, s.used_flags + n_flags)) return -3;
  int issue = g_issues++;
  for (int i = 0; i < n; ++i) {
    bool gated = true;
    for (const PlanCopy& copy : plan.peers[i]) {
      hsa_signal_t done = s.data[s.used_data++];
      hsa_signal_store_relaxed(done, 1);
      hsa_status_t st = queue_copy(s, k, (void*)copy.dst, (const void*)(src_base + copy.src_offset), copy.bytes, done,
                                   plan.engines[i], gated);
      if (st != HSA_STATUS_SUCCESS) return -100 - (int)st;
      gated = false;
    }
    if (n_flags == 0) continue;
    hsa_signal_t done = s.flag[s.used_flags++];
    hsa_signal_store_relaxed(done, 1);
    hsa_status_t st = queue_copy(s, k, flag_target(plan.flags[i], issue, i), (const void*)flag_src, 4, done,
                                 plan.engines[i], gated);
    if (st != HSA_STATUS_SUCCESS) return -200 - (int)st;
  }
  return 0;
}

// Whether this library can issue sends from a kernel: built with the KFD thunk.
int sx_kernel_issue() { return XDIT_SDMA_THUNK; }

// A ring on each of `engines` (sx_engine_plan with `kernel`), for sx_plan_launch; plans
// created afterwards on these engines can be launched. -20 if built without the thunk.
int sx_rings_create(const int* engines, int n) {
#if XDIT_SDMA_THUNK
  if (int rc = thunk_init()) return rc;
  if (g_chunk == nullptr && !template_chunk(0)) return -29;
  for (int i = 0; i < n; ++i) {
    if (engines[i] < 0 || engines[i] >= kMaxEngines || !(kKernelEngines >> engines[i] & 1)) return -28;
    if (int rc = ring_create(engines[i])) return rc;
  }
  return 0;
#else
  return -20;
#endif
}

// Opens a call whose sends a kernel issues: there is nothing to arm, the call only counts,
// for sx_debug_drop_flag.
int sx_call_begin() {
  ++g_calls;
  g_issues = 0;
  return 0;
}

// Enqueues on `stream` the kernel that issues plan `id`, its sources at src_base + their
// offsets: the copies start once the stream reaches this point. `own`, if not 0, is an array
// of a word per peer of the plan: each peer's engine sets its word behind the plan's commands.
int sx_plan_launch(int id, uint64_t src_base, hipStream_t stream, uint64_t own) {
#if XDIT_SDMA_THUNK
  if (id < 0 || id >= (int)g_plans.size() || !g_plans[id].live) return -2;
  const Plan& plan = g_plans[id];
  if (plan.issue == nullptr) return -3;
  int n = (int)plan.peers.size(), drop = -1;
  if (g_calls - 1 == g_drop_call && g_issues == g_drop_issue) {
    drop = g_drop_index;
    g_drop_call = g_drop_issue = g_drop_index = -1;
  }
  ++g_issues;
  if (n == 0) return 0;
  const IssuePeer* peers = (const IssuePeer*)plan.issue;
  const IssueCopy* copies = (const IssueCopy*)(peers + n);
  if (plan.many)
    hipLaunchKernelGGL(issue_many, dim3(n), dim3(kLanes), 0, stream, peers, copies, plan.stride, src_base, drop,
                       (uint64_t)g_scratch, own);
  else
    hipLaunchKernelGGL(issue_plan, dim3(n), dim3(1), 0, stream, peers, copies, src_base, drop, (uint64_t)g_scratch,
                       own);
  return hipGetLastError() == hipSuccess ? 0 : -1;
#else
  return -20;
#endif
}

// Test hook: the bytes of commands a kernel has handed to `engine`'s ring so far.
int sx_debug_ring_issued(int engine, uint64_t* out) {
#if XDIT_SDMA_THUNK
  if (engine < 0 || engine >= kMaxEngines || g_rings[engine].words == nullptr) return -1;
  *out = *g_rings[engine].wptr;
  return 0;
#else
  return -20;
#endif
}

// Enqueues on `stream` a wait until the `count` 32-bit flags at `words`, all but word `skip`,
// read 1, then resets them to 0; and the same for the `more_count` flags at `more`, if any,
// whose timeout reports as `more_tag`. After `seconds` a wait that is still missing flags is
// recorded (sx_peek_error, sx_take_error); then the stream moves on, or with `block` stays held
// (for the host to abort the process).
int sx_wait_flags(hipStream_t stream, uint64_t words, int count, int skip, double seconds, int tag, int call,
                  int block, uint64_t more, int more_count, int more_tag) {
  if (count > 64 || more_count > 64) return -1;
  unsigned long long budget = (unsigned long long)(seconds * (double)g_ticks_per_s);
  hipLaunchKernelGGL(wait_flags, dim3(1), dim3(1), 0, stream, (int*)words, count, skip, budget, g_error, tag, call,
                     block, (int*)more, more_count, more_tag);
  return hipGetLastError() == hipSuccess ? 0 : -2;
}

// As sx_take_error, without clearing the record: for a watchdog that polls it.
int sx_peek_error(int* tag, int* call, uint64_t* missing) {
  volatile SxError* e = g_error;
  if (e == nullptr) return 0;
  unsigned long long count = e->count;
  if (count == 0) return 0;
  *tag = e->tag;
  *call = e->call;
  *missing = e->missing;
  return (int)(count > 0x7fffffff ? 0x7fffffff : count);
}

// Returns how many waits that timed out hold their stream now (0 if none), and the tag, call id
// and missing-flag mask of one of them. sx_take_error does not clear it: a held stream stays held.
int sx_peek_held(int* tag, int* call, uint64_t* missing) {
  volatile SxError* e = g_error;
  if (e == nullptr) return 0;
  unsigned long long held = e->held;
  if (held == 0) return 0;
  *tag = e->held_tag;
  *call = e->held_call;
  *missing = e->held_missing;
  return (int)(held > 0x7fffffff ? 0x7fffffff : held);
}

// Returns how many bounded waits ran out since the last call (0 if none) and the first one's
// tag, call id and missing-flag mask; clears the record.
int sx_take_error(int* tag, int* call, uint64_t* missing) {
  volatile SxError* e = g_error;
  if (e == nullptr) return 0;
  unsigned long long count = e->count;
  if (count == 0) return 0;
  *tag = e->tag;
  *call = e->call;
  *missing = e->missing;
  e->count = 0;
  return (int)(count > 0x7fffffff ? 0x7fffffff : count);
}

// Test hook: in the `ahead`-th call armed from now (1 = the next), issue `issue` of that call
// (plans count in the order they are issued) loses its flag write to peer index `index`: it
// goes to a scratch word instead.
int sx_debug_drop_flag(int ahead, int issue, int index) {
  g_drop_call = g_calls + ahead - 1;
  g_drop_issue = issue;
  g_drop_index = index;
  return 0;
}

}
