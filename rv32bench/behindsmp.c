// ide.c's writes behind the CPU and diskundo.c on two real harts (QEMU -smp 2, a thread of the host for each, with its weak memory
// order if it has one): what behindtest.c can't show, whose threads only change over at marked places. The files are in memory,
// behind a lock for each call, as ESP-IDF's VFS has it for the card; no power cuts and no errors here. Each read has what was
// written last; the images at any moment are what they were after the first n writes, with the next one partly done at most.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define LOOK 40                    // (how seldom the images are looked at)
volatile uint32_t hart1_go __attribute__((section(".data"))) = 0;   // (crt0.S: the second hart waits for it)
typedef struct { uint8_t *data; uint32_t size; } Mem;
static Mem mem[3];                 // image 0, image 1, image 0's .old
static struct { Mem *m; uint32_t at; } hf[32];
static int lock_;
static void lock(void) { while (__atomic_exchange_n(&lock_, 1, __ATOMIC_ACQUIRE)) ; }
static void unlock(void) { __atomic_store_n(&lock_, 0, __ATOMIC_RELEASE); }
static uint32_t rs[2] = {12345, 777};
static int hart(void) { int h; __asm__("csrr %0, mhartid" : "=r"(h)); return h; }
static uint32_t rnd(uint32_t n) { uint32_t *r = &rs[hart()]; *r ^= *r << 13; *r ^= *r >> 17; *r ^= *r << 5; return n ? *r % n : *r; }
static void spin(uint32_t n) { for (volatile uint32_t i = 0; i < n; i++) ; }
static Mem *of(const char *p) { return !strcmp(p, "a") ? &mem[0] : !strcmp(p, "b") ? &mem[1] : !strcmp(p, "a.old") ? &mem[2] : NULL; }
int t_open(const char *p, int flags, ...) {
  Mem *m = of(p); int k = -1; lock();
  if (flags & O_TRUNC) m->size = 0;
  for (int i = 0; i < 32 && k < 0; i++) if (!hf[i].m) { hf[i].m = m; hf[i].at = 0; k = i; }
  unlock(); return k;
}
int t_close(int fd) { lock(); hf[fd].m = NULL; unlock(); return 0; }
off_t t_lseek(int fd, off_t o, int w) { lock(); if (w == SEEK_END) o += hf[fd].m->size; hf[fd].at = o; unlock(); return o; }
#define LIMIT (40u << 20)
ssize_t t_write(int fd, const void *b, size_t n) {
  if (n > 512 && rnd(3) == 0) n = 512 * (1 + rnd(n / 512));
  lock(); Mem *m = hf[fd].m; const uint32_t at = hf[fd].at;
  if (at + n > LIMIT) { unlock(); return -1; }
  if (at > m->size) memset(m->data + m->size, 0, at - m->size);
  memcpy(m->data + at, b, n); hf[fd].at += n; if (at + n > m->size) m->size = at + n;
  unlock(); if (rnd(4) == 0) spin(rnd(3000));
  return n;
}
ssize_t t_read(int fd, void *b, size_t n) {
  if (n > 512 && rnd(3) == 0) n = 512 * (1 + rnd(n / 512));
  lock(); Mem *m = hf[fd].m; const uint32_t at = hf[fd].at;
  if (at >= m->size) n = 0; else if (at + n > m->size) n = m->size - at;
  memcpy(b, m->data + at, n); hf[fd].at += n; unlock(); return n;
}
int t_fsync(int fd) { return 0; }
int t_stat(const char *p, struct stat *st) { memset(st, 0, sizeof *st); if (!of(p)->size) { errno = ENOENT; return -1; } st->st_size = of(p)->size; st->st_mtime = 1600000000; return 0; }
time_t t_time(time_t *t) { return 1600000000; }
int t_unlink(const char *p) { of(p)->size = 0; return 0; }
// (FILEs: a number is enough, but for block_device_init()'s few calls)
typedef struct { int fd; } F;
static F *f_open(const char *p, const char *m) { F *f = malloc(sizeof *f); f->fd = t_open(p, strchr(m, '+') ? O_RDWR : O_RDONLY); return f; }
static int f_close(F *f) { t_close(f->fd); free(f); return 0; }
static size_t f_read(void *b, size_t s, size_t n, F *f) { size_t k = s * n, d = 0; while (d < k) { ssize_t r = t_read(f->fd, (char *)b + d, k - d); if (r <= 0) break; d += r; } return d / s; }
static size_t f_write(const void *b, size_t s, size_t n, F *f) { abort(); }
static uint8_t *arena; static size_t arena_at;
static void *a_malloc(size_t n) { arena_at = (arena_at + 15) & ~15u; void *p = arena + arena_at; arena_at += n; return p; }
void *pcmalloc(long n) { return memset(a_malloc(n), 0, n); }
static char *a_strdup(const char *s) { return strcpy(a_malloc(strlen(s) + 1), s); }
void *rawsd;
#define open t_open
#define close t_close
#define write t_write
#define read t_read
#define lseek t_lseek
#define fsync t_fsync
#define stat(p, s) t_stat(p, s)
#define time t_time
#define unlink t_unlink
#include "../diskundo.c"
#undef stat
#undef time
#undef SECTOR
#undef MAGIC
#undef FORMAT
#undef FIRST
#define FILE F
#define fopen f_open
#define fclose f_close
#define fread f_read
#define fwrite f_write
#define fileno(f) ((f)->fd)
#define fseeko(f, o, w) (t_lseek((f)->fd, o, w), 0)
#define ftello(f) ((off_t)hf[(f)->fd].at)
#define fflush(f) 0
#define perror(s) ((void)0)
#define malloc a_malloc
#define strdup a_strdup
#define free(p) ((void)0)
#ifndef IDE_C
#define IDE_C "../ide.c"
#endif
#include IDE_C
#undef malloc
#undef free
static volatile int stop_, run_, idle_;
void hart1(void) {
  for (;;) {
    __atomic_store_n(&idle_, 1, __ATOMIC_SEQ_CST);
    while (!__atomic_load_n(&run_, __ATOMIC_ACQUIRE)) ;
    __atomic_store_n(&idle_, 0, __ATOMIC_SEQ_CST);
    while (!__atomic_load_n(&stop_, __ATOMIC_ACQUIRE)) if (!ide_behind_work()) spin(20);
    __atomic_store_n(&run_, 0, __ATOMIC_SEQ_CST);
  }
}
static unsigned long naps[2];
static void nap(void) { naps[hart()]++; spin(30); }
static void wake(void) {}
static const int N[2] = {64 * 66 + 21, 64 * 20 + 3};
static uint8_t *now_[2], *shot[2];
typedef struct { int d; uint32_t s, n; uint8_t *data; } W;
static W *w; static uint32_t wn, done; static uint8_t *cardis[2];
static void bad(const char *what) { printf("behindsmp: WRONG: %s\n", what); exit(1); }
// the images at this moment: as after the first k writes, the next one partly there
static void prefix(void) {
  lock(); for (int d = 0; d < 2; d++) memcpy(shot[d], mem[d].data, N[d] * 512u); unlock();
  for (;; done++) {
    int same = 1;
    for (int d = 0; d < 2 && same; d++) same = !memcmp(shot[d], cardis[d], N[d] * 512u);
    if (same) return;
    if (done == wn) bad("a card that no number of writes gives");
    W *x = &w[done]; uint8_t *c = cardis[x->d] + x->s * 512;
    // partly done?
    int part = 1;
    for (uint32_t i = 0; i < x->n * 512 && part; i += 512) part = !memcmp(shot[x->d] + x->s * 512 + i, c + i, 512) || !memcmp(shot[x->d] + x->s * 512 + i, x->data + i, 512);
    if (part) {
      uint8_t *keep = malloc(x->n * 512); memcpy(keep, c, x->n * 512);
      memcpy(c, shot[x->d] + x->s * 512, x->n * 512);
      same = 1; for (int d = 0; d < 2 && same; d++) same = !memcmp(shot[d], cardis[d], N[d] * 512u);
      memcpy(c, keep, x->n * 512); free(keep);
      if (same) return;
    }
    memcpy(c, x->data, x->n * 512);
  }
}
int main(void) {
  arena = malloc(6 << 20);
  for (int i = 0; i < 3; i++) mem[i].data = malloc(LIMIT + 65536);
  long seed = 1, rounds = 20;
  {
#undef FILE
#undef fopen
#undef fclose
    FILE *c = fopen("behindsmp.cfg", "r");
    if (c) { fscanf(c, "%ld %ld", &seed, &rounds); fclose(c); }
  }
  rs[0] = seed * 2654435761u | 1;
  rs[1] = seed * 40503u | 1;
  w = malloc(4096 * sizeof *w);
  for (int d = 0; d < 2; d++) {
    now_[d] = malloc(N[d] * 512); shot[d] = malloc(N[d] * 512); cardis[d] = malloc(N[d] * 512); mem[d].size = N[d] * 512;
    for (uint32_t i = 0; i < N[d] * 128u; i++) ((uint32_t *)mem[d].data)[i] = rnd(0);
  }
  hart1_go = 1;
  unsigned long reads = 0, writes = 0, looks = 0, back = 0, waited = 0, most = 0;
  static uint8_t buf[256 * 512];
  for (long r = 0; r < rounds; r++) {
    for (int d = 0; d < 2; d++) { memcpy(now_[d], mem[d].data, N[d] * 512); memcpy(cardis[d], mem[d].data, N[d] * 512); }
    uint8_t *before = malloc(N[0] * 512); memcpy(before, now_[0], N[0] * 512);
    wn = done = 0; arena_at = 0;
    DiskUndo *du = du_open("a", rnd(0), 1u << 30);
    if (!du) bad("du_open");
    du_syncing(du); du_synced(du); du_snapshot(du, r * 2 + 2, 0);
    IDEIFState *i1 = ide_allocate(14, NULL, NULL), *i2 = rnd(2) ? i1 : ide_allocate(15, NULL, NULL);
    ide_attach(i1, 0, "a"); ide_attach(i2, i1 == i2, "b");
    BlockDevice *bs[2] = {i1->drives[0]->bs, i2->drives[i1 == i2]->bs};
    ide_set_undo(i1, 0, du);
    if (ide_behind_start(wake, nap)) bad("start");
    while (!idle_) ;
    stop_ = 0; __atomic_store_n(&run_, 1, __ATOMIC_SEQ_CST);
    uint32_t near = 0; const int small = rnd(3) == 0;
    for (int k = 300 + rnd(900); k > 0; k--) {
      const int d = rnd(4) == 0; const uint32_t n = 1 + rnd(small ? 1 : rnd(3) ? 9 : rnd(8) ? 128 : 256);
      uint32_t s = rnd(3) ? near + rnd(64) : rnd(N[d]); if (s + n > N[d]) s = N[d] - n; near = s;
      if (rnd(3) == 0) {
        if (bs[d]->read_async(bs[d], s, buf, n, NULL, NULL)) bad("a read failed");
        if (memcmp(buf, now_[d] + s * 512, n * 512)) bad("a read");
        reads++;
      } else {
        W *x = &w[wn]; *x = (W){d, s, n, malloc(n * 512)};
        for (uint32_t j = 0; j < n * 128; j++) ((uint32_t *)x->data)[j] = rnd(0);
        wn++;
        if (bs[d]->write_async(bs[d], s, x->data, n, NULL, NULL)) bad("a write failed");
        memcpy(now_[d] + s * 512, x->data, n * 512);
        writes++; const unsigned long q = wb.in - __atomic_load_n(&wb.out, __ATOMIC_ACQUIRE); waited += q; if (q > most) most = q;
      }
      if (rnd(LOOK) == 0) prefix(), looks++;
      if (rnd(LOOK * 3) == 0) { if (ide_behind_flush() || memcmp(mem[0].data, now_[0], N[0] * 512) || memcmp(mem[1].data, now_[1], N[1] * 512)) bad("a flush"); }
      if (rnd(10) == 0) spin(rnd(20000));
    }
    __atomic_store_n(&stop_, 1, __ATOMIC_SEQ_CST); while (run_) ;
    if (ide_behind_end()) bad("left over");
    if (memcmp(mem[0].data, now_[0], N[0] * 512) || memcmp(mem[1].data, now_[1], N[1] * 512)) bad("the end");
    for (uint32_t i = 0; i < wn; i++) free(w[i].data);
    for (int d = 0; d < 2; d++) { BlockDeviceFile *bf = bs[d]->opaque; t_close(bf->f->fd); t_close(bf->fr->fd); if (bf->fo) t_close(bf->fo->fd); }
    if (rnd(2)) { if (du_go_back(du, DU_NEWEST) || memcmp(mem[0].data, before, N[0] * 512)) bad("back at the point"); back++; }
    du_close(du); free(before);
  }
  printf("behindsmp: seed %ld fine: %lu reads, %lu writes, %lu looks at the card, %lu times back; %.1f waited on average, %lu at most; naps %lu %lu\n", seed, reads, writes, looks, back, (double)waited / writes, most, naps[0], naps[1]);
  return 0;
}
