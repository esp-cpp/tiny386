// tiny386 under qemu-system-riscv32 (bare metal, semihosting): the PC core's
// machine without the firmware, on a clock made of instructions (1 us = 10),
// so a run is the same every time: for testing the fast path and the
// recompiler against each other.
//
//   bench.cfg:  <ini file>
//               <millions of instructions>
//               <frame dump file or ->
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/times.h>
#include <time.h>

#include "pc.h"

// QEMU's semihosting: SYS_CLOCK (centiseconds of the host since the start)
static long semihost(long op, void *arg) {
  register long a0 asm("a0") = op;
  register void *a1 asm("a1") = arg;
  asm volatile(".option push\n.option norvc\nslli zero, zero, 0x1f\nebreak\nsrai zero, zero, 7\n.option pop"
               : "+r"(a0) : "r"(a1) : "memory");
  return a0;
}
static double host_seconds(void) { return semihost(0x10, 0) / 100.0; }

static PC *pc;
// the recompiler's code memory (fast_jit.h)
static uint32_t jit_mem[(512 << 10) / 4] __attribute__((aligned(64)));
const void *jit_stats(void);
static uint16_t *fb;

// (a halted CPU runs no instructions: its time goes on by the steps it idles)
static uint64_t idle_us;
static uint64_t virt_us(void) { return pc ? (uint64_t)cpui386_get_cycle(pc->cpu) / 10 + idle_us : 0; }
uint32_t get_uticks(void) { return (uint32_t)virt_us(); }

// the guest's wall clock: 2026-01-01 plus the instructions' time
int clock_gettime(clockid_t id, struct timespec *ts) {
  const uint64_t us = virt_us();
  ts->tv_sec = 1767225600 + (time_t)(us / 1000000);
  ts->tv_nsec = (long)(us % 1000000) * 1000;
  return 0;
}
int _gettimeofday(struct timeval *tv, void *tz) {
  struct timespec ts;
  clock_gettime(0, &ts);
  tv->tv_sec = ts.tv_sec;
  tv->tv_usec = ts.tv_nsec / 1000;
  return 0;
}
clock_t _times(struct tms *t) { return 0; }
int fsync(int fd) { return 0; }

void *bigmalloc(size_t size) { return calloc(1, size); }

static char *hole;
static long hole_used, hole_size;
void pcmalloc_init(void *ptr, long len) { hole = ptr; hole_size = len; hole_used = 0; }
void *pcmalloc(long size) {
  size = (size + 31) / 32 * 32;
  if (hole && hole_used + size <= hole_size) {
    void *p = hole + hole_used;
    hole_used += size;
    return p;
  }
  return calloc(1, size);
}

int load_rom(void *phys_mem, const char *file, uword addr, int backward) {
  FILE *f = fopen(file, "rb");
  if (!f) {
    printf("bench: no %s\n", file);
    exit(2);
  }
  fseek(f, 0, SEEK_END);
  long len = ftell(f);
  rewind(f);
  fread((char *)phys_mem + (backward ? addr - len : addr), 1, len, f);
  fclose(f);
  return (int)len;
}

void *rawsd;
void (*_Atomic esp32_send_packet)(uint8_t *buf, int size);

// a bench.cfg line after the three: NAME=value (TRACE: a state line every that many instructions)
static char cfg_extra[512];
static long getenv_long(const char *name, long dflt) {
  const char *p = strstr(cfg_extra, name);
  return p && p[strlen(name)] == '=' ? atol(p + strlen(name) + 1) : dflt;
}

static uint32_t fnv(const void *p, size_t n, uint32_t h) {
  const uint8_t *b = p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u;
  return h;
}

// the guest's RAM, less 0xa0000-0x100000 (tiny386's own structures, host pointers, live there)
static uint32_t ram_hash(size_t size) {
  uint32_t h = fnv(pc->phys_mem, size < 0xa0000 ? size : 0xa0000, 2166136261u);
  return size > 0x100000 ? fnv(pc->phys_mem + 0x100000, size - 0x100000, h) : h;
}

#ifdef PC_SNAPSHOT
// snap.bin: the idle time, then pc_snapshot()'s. SNAP_AT=<thousands of instructions>: written there, the run goes on
// (SNAP_STOP=1: ends); SNAP_LOAD=1: a run begins with it. Both must end alike.
void set_uticks(uint32_t now) { (void)now; }   // (idle_us, and the CPU's count of instructions)
static FILE *snap_file;
static int snap_write(void *user, void *data, size_t size) { return fwrite(data, 1, size, snap_file) != size; }
static int snap_read(void *user, void *data, size_t size) {
  return data ? fread(data, 1, size, snap_file) != size : fseek(snap_file, size, SEEK_CUR);
}
static void snap(int loading) {
  snap_file = fopen("snap.bin", loading ? "rb" : "wb");
  if (!snap_file) {
    printf("bench: no snap.bin\n");
    exit(2);
  }
  Snapshot sn = {.mode = loading ? SNAP_LOAD : SNAP_SAVE, .io = loading ? snap_read : snap_write};
  snap_bytes(&sn, &idle_us, sizeof(idle_us));
  int r = pc_snapshot_memory(pc, &sn);
  if (loading) {   // (looked at first: that must leave the machine as it is)
    const long at = ftell(snap_file), count = cpui386_get_cycle(pc->cpu);
    sn.mode = SNAP_CHECK;
    r |= pc_snapshot(pc, &sn) | (cpui386_get_cycle(pc->cpu) != count);
    sn.mode = SNAP_LOAD;
    fseek(snap_file, at, SEEK_SET);
  }
  r |= pc_snapshot(pc, &sn);
  printf("bench: snapshot %s at %ld: %s, %ld bytes\n", loading ? "read" : "written", cpui386_get_cycle(pc->cpu),
         r ? "FAILED" : "fine", ftell(snap_file));
  fclose(snap_file);
  if (r) exit(3);
}
#endif

static int drawn;
static void redraw(void *o, int x, int y, int w, int h) { drawn++; }


#ifdef IDE_WRITE_BEHIND_KB
/* The disks' writes: there's no other thread here, so each gets its turn some steps later, or when the CPU waits for it */
#include "ide.h"
static unsigned long behind_writes, behind_naps;
static int behind_now;   /* EXTRA=BEHIND_NOW=1: or at once, as without IDE_WRITE_BEHIND_KB */
static void behind_wake(void) { if (behind_now && ide_behind_work()) behind_writes++; }
static void behind_nap(void)
{
  static int busy;   /* (the other one's nap: it tries again what the image's file refused) */
  if (busy) { printf("bench: a write that fails\n"); exit(1); }
  busy = 1;
  behind_naps++;
  if (ide_behind_work()) behind_writes++;
  busy = 0;
}
#endif

int main(void) {
  char ini[256], dump[256];
  long millions = 0;
  FILE *c = fopen("bench.cfg", "r");
  if (!c || fscanf(c, "%255s %ld %255s", ini, &millions, dump) != 3 || (fgets(cfg_extra, sizeof cfg_extra, c), 0)) {
    printf("bench: bench.cfg: <ini> <millions> <dump|->\n");
    return 2;
  }
  fclose(c);
  static PCConfig conf;
  conf.mem_size = 16 << 20;
  conf.vga_mem_size = 1 << 20;
  conf.cpu_gen = 5;
  conf.fpu = 1;
  conf.fill_cmos = 1;
  conf.width = 800;
  conf.height = 600;
  if (ini_parse(ini, parse_conf_ini, &conf)) {
    printf("bench: can't read %s\n", ini);
    return 2;
  }
  fb = calloc((size_t)conf.width * conf.height, 2);
  pc = pc_new(redraw, NULL, (u8 *)fb, &conf);
  pc->full_update = 1;
  load_bios_and_reset(pc);
  const long target = millions * 1000000L;
  long next_report = 0, next_trace = 0, idle_steps = 0;
  const long trace_every = getenv_long("TRACE", 0);
  const size_t trace_ram = (size_t)getenv_long("TRACE_RAM", 1 << 20);
  const double t0 = host_seconds();
#ifdef PC_SNAPSHOT
  long snap_at = getenv_long("SNAP_AT", 0) * 1000;
  if (getenv_long("SNAP_LOAD", 0)) snap(1);
#endif
#ifdef IDE_WRITE_BEHIND_KB
  if (ide_behind_start(behind_wake, behind_nap)) printf("bench: no memory for the disks' writes\n");
  uint32_t turn = 1;
  behind_now = getenv_long("BEHIND_NOW", 0);
#endif
  while (cpui386_get_cycle(pc->cpu) < target && pc->shutdown_state != 8) {
    const long before = cpui386_get_cycle(pc->cpu);
#ifdef IDE_WRITE_BEHIND_KB
    turn = turn * 1103515245 + 12345;
    if ((turn >> 16) % 256 == 0 && ide_behind_work()) behind_writes++;
#endif
#ifdef PC_SNAPSHOT
    if (snap_at && before >= snap_at) {
      snap_at = 0;
#ifdef IDE_WRITE_BEHIND_KB
      ide_behind_flush();
#endif
      snap(0);
      if (getenv_long("SNAP_STOP", 0)) return 0;
    }
#endif
    pc_step(pc);
    if (cpui386_get_cycle(pc->cpu) == before) {
      idle_us += 50;
      if (++idle_steps > 5000) break;   // (halted for good: a test program's end)
    } else {
      idle_steps = 0;
    }
    pc_vga_step(pc);
    long n = cpui386_get_cycle(pc->cpu);
    if (n >= next_report) {
      next_report = n + 50000000L;
      printf("bench: %ld M instructions, %.1f s\n", n / 1000000, host_seconds() - t0);
    }
    if (trace_every && n >= next_trace) {
      // the state at this count: registers (tiny386's) and RAM
      next_trace = (n / trace_every + 1) * trace_every;
      CPUI386_State st;
      cpui386_get_state(pc->cpu, &st);
      printf("trace %ld: state %08x ram %08x\n", n, fnv(&st, sizeof(st), 2166136261u),
             ram_hash(trace_ram));
    }
  }
#ifdef IDE_WRITE_BEHIND_KB
  printf("bench: %lu writes behind the CPU, the CPU waited for %lu", behind_writes, behind_naps);
  printf(", %d missing\n", ide_behind_end());
#endif
  const double secs = host_seconds() - t0;
  const long n = cpui386_get_cycle(pc->cpu);
  printf("bench: done: %ld instructions in %.2f s (%.2f M/s under QEMU); %d frames\n", n, secs,
         secs > 0 ? n / secs / 1e6 : 0.0, drawn);
  printf("bench: ram hash %08x, frame hash %08x\n", ram_hash(conf.mem_size),
         fnv(fb, (size_t)conf.width * conf.height * 2, 2166136261u));
  {
    // DUMP=<address>: nine words there (a test program's registers and flags)
    const long at = getenv_long("DUMP", 0);
    if (at > 0 && at + 36 <= conf.mem_size) {
      printf("dump:");
      for (int i = 0; i < 9; i++) printf(" %08x", ((uint32_t *)(pc->phys_mem + at))[i]);
      printf("\n");
    }
  }
#ifdef FAST_JIT
  {
    struct jit_stats { unsigned long blocks, uops, bytes, calls, ran, flushes, pd_flushes; };
    const struct jit_stats *j = (const struct jit_stats *)jit_stats();
    printf("jit: %lu blocks compiled (%lu uops, %lu KB), %lu flushes, blocks' %lu; %lu calls ran %lu uops (%.0f%% of the instructions)\n",
           j->blocks, j->uops, j->bytes >> 10, j->flushes, j->pd_flushes, j->calls, j->ran, 100.0 * j->ran / (double)n);
  }
#endif
#if defined(FAST_JIT) && defined(JIT_EXIT_STATS)
  {
    extern unsigned long jit_exit_uop[], jit_exit_steps, jit_exit_jump, jit_exit_why[9];
    extern const int jit_pd_n;
    printf("jit exits: %lu jumps not followed (no link %lu, other block %lu, out of the window %lu, code16 %lu, "
           "span %lu, ep %lu, gen %lu, no code %lu, other %lu), %lu out of steps; before uops:", jit_exit_jump,
           jit_exit_why[0], jit_exit_why[1], jit_exit_why[2], jit_exit_why[3], jit_exit_why[4], jit_exit_why[5],
           jit_exit_why[6], jit_exit_why[7], jit_exit_why[8], jit_exit_steps);
    for (int i = 0; i < jit_pd_n; i++)
      if (jit_exit_uop[i]) printf(" %d:%lu", i, jit_exit_uop[i]);
    printf("\n");
  }
#endif
#ifdef FAST_JIT
  {
    // JITDUMP=1: the recompiler's code into jit.bin (objdump -b binary -m riscv:rv32 -D)
    extern u32 *jit_dump_end(void);
    if (getenv_long("JITDUMP", 0)) {
      FILE *f = fopen("jit.bin", "wb");
      if (f) { fwrite(jit_mem, 1, (size_t)((char *)jit_dump_end() - (char *)jit_mem), f); fclose(f); }
    }
  }
#endif
  if (strcmp(dump, "-")) {
    FILE *f = fopen(dump, "wb");
    if (f) {
      fwrite(fb, 2, (size_t)conf.width * conf.height, f);
      fclose(f);
    }
  }
  return 0;
}


void *jit_code_alloc(size_t *bytes) { if (*bytes > sizeof(jit_mem)) *bytes = sizeof(jit_mem); return jit_mem; }
void jit_code_sync(void *code, size_t bytes) { __asm__ volatile("fence.i" ::: "memory"); }
