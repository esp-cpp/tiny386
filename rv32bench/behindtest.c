// ide.c's writes behind the CPU (IDE_WRITE_BEHIND_KB), its cache and diskundo.c, under QEMU: two disks, and two threads (on a stack
// each) that change over at random places, also in the middle of what they read from and write to the card. The power goes anywhere,
// the card fails for a while or for good. What must hold:
//   1. each read has what was written last, wherever that is, or fails if the card does;
//   2. after a power cut the images are what they were after the first n writes, with the next one half done at most: both of them;
//   3. an image that goes back to a point is what it was there; one that has a point and no changes since is what it was there;
//   4. a write is only refused when the card failed, and then isn't in the image; what was taken is, in the end, or is counted: all
//      of it if the card works again;
//   5. no point is lost by an error of the image alone.
#include <fcntl.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static const char *const kImage = "behind0.img", *const kImage2 = "behind1.img";
static const char *const kName[2] = {"behind0.img", "behind1.img"};
#include "testfiles.h"
#undef stat
#undef time

// ---- the two threads: one runs until it changes over
static uint32_t *co_sp[2];   // (the CPU's, the other's)
static int who, other_lives;
void co_switch(uint32_t **from, uint32_t **to);
__asm__(".text\n.globl co_switch\nco_switch:\n addi sp,sp,-112\n"
        " sw ra,0(sp)\n sw s0,4(sp)\n sw s1,8(sp)\n sw s2,12(sp)\n sw s3,16(sp)\n sw s4,20(sp)\n sw s5,24(sp)\n sw s6,28(sp)\n"
        " sw s7,32(sp)\n sw s8,36(sp)\n sw s9,40(sp)\n sw s10,44(sp)\n sw s11,48(sp)\n"
        " fsw fs0,52(sp)\n fsw fs1,56(sp)\n fsw fs2,60(sp)\n fsw fs3,64(sp)\n fsw fs4,68(sp)\n fsw fs5,72(sp)\n fsw fs6,76(sp)\n"
        " fsw fs7,80(sp)\n fsw fs8,84(sp)\n fsw fs9,88(sp)\n fsw fs10,92(sp)\n fsw fs11,96(sp)\n"
        " sw sp,0(a0)\n lw sp,0(a1)\n"
        " lw ra,0(sp)\n lw s0,4(sp)\n lw s1,8(sp)\n lw s2,12(sp)\n lw s3,16(sp)\n lw s4,20(sp)\n lw s5,24(sp)\n lw s6,28(sp)\n"
        " lw s7,32(sp)\n lw s8,36(sp)\n lw s9,40(sp)\n lw s10,44(sp)\n lw s11,48(sp)\n"
        " flw fs0,52(sp)\n flw fs1,56(sp)\n flw fs2,60(sp)\n flw fs3,64(sp)\n flw fs4,68(sp)\n flw fs5,72(sp)\n flw fs6,76(sp)\n"
        " flw fs7,80(sp)\n flw fs8,84(sp)\n flw fs9,88(sp)\n flw fs10,92(sp)\n flw fs11,96(sp)\n"
        " addi sp,sp,112\n ret\n");
static unsigned long turns, in_reads, in_writes, naps;
static void change_over(void) {
  if (!other_lives) return;
  turns++;
  const int me = who;
  who = !me;
  co_switch(&co_sp[me], &co_sp[!me]);
}
static int seldom[2] = {4, 4};   // (how seldom each lets the other go on, this session)
static void point(void) { if (rnd(seldom[who]) == 0) change_over(); }
static void nap(void) { if (who == 0) naps++; change_over(); }
static void wake(void) {}

// ---- ide.c's files: testfiles.h's, in pieces, and those of an image whose writes wait can fail too: its handle for writes, and
// those for reads, which are dead then until they are opened again; and that may not work for a while
static long ifail = -1, ifail_more, ifailing, rfail = -1, no_open;
static unsigned long ifails, rfails, no_opens;
static int idead = -1, iwrites_fd[2] = {-1, -1};   // (idead: the handle that failed, for good)
static int may_fail[2];                            // (the image's files: its writes wait)
static uint8_t rdead[64];
static int reads_fd[64];                           // (1 + the image's number)
static ssize_t y_read(int fd, void *buf, size_t size) {
  point();
  if (fd < 64 && reads_fd[fd] && may_fail[reads_fd[fd] - 1]) {
    if (rfail >= 0 && rfail-- == 0) { rdead[fd] = 1; rfails++; if (rnd(3) == 0) no_open = rnd(4); }
    if (rdead[fd]) { memset(buf, 0x55, size); return -1; }
  }
  if (size > 512 && rnd(3) == 0) size = 512 * (1 + rnd(size / 512));
  const ssize_t r = t_read(fd, buf, size);
  if (who == 0) in_reads++;
  point();
  return r;
}
static ssize_t y_write(int fd, const void *buf, size_t size) {
  point();
  if (size > 512 && rnd(3) == 0) size = 512 * (1 + rnd(size / 512));
  if (fd == iwrites_fd[0] || fd == iwrites_fd[1]) {
    if (ifail >= 0 && ifail-- == 0) { ifailing = 1 + ifail_more; ifails++; if (rnd(3) == 0) no_open = rnd(6); }
    if (ifailing > 0) {
      ifailing--;
      if (idead != fd) t_write(fd, buf, rnd(size / 512 + 1) * 512);
      idead = fd;
    }
    if (idead == fd) return -1;
  }
  const ssize_t r = t_write(fd, buf, size);
  if (who == 1) in_writes++;
  point();
  return r;
}
static FILE *y_fopen(const char *path, const char *mode) {
  if (no_open > 0) { no_open--; no_opens++; return NULL; }
  FILE *f = fopen(path, mode);
  if (!f) return NULL;
  for (int i = 0; i < 16; i++)
    if (!fds[i]) {
      fds[i] = fileno(f) + 1;
      fd_dirty[i] = fd_dead[i] = 0;
      fd_image[i] = !strcmp(path, kImage) ? 1 : 2;
      if (strchr(mode, '+')) iwrites_fd[fd_image[i] - 1] = fileno(f);
      else if (fileno(f) < 64) rdead[fileno(f)] = 0, reads_fd[fileno(f)] = fd_image[i];
      return f;
    }
  printf("behindtest: files left open\n");
  exit(1);
}
static int y_fclose(FILE *f) {
  const int fd = fileno(f), i = slot(fd);
  if (fd_dirty[i]) { if (idead != fd) t_fsync(fd); else *(fd_image[i] == 2 ? &image2_time : &image_time) = clock_now & ~1; }
  if (idead == fd) idead = -1;
  for (int d = 0; d < 2; d++) if (iwrites_fd[d] == fd) iwrites_fd[d] = -1;
  if (fd < 64) reads_fd[fd] = 0;
  fds[i] = 0;
  return fclose(f);
}
// (its memory: gone with each session)
static uint8_t *arena;
static size_t arena_at;
#define ARENA (4u << 20)
static void *y_malloc(size_t n) {
  arena_at = (arena_at + 15) & ~(size_t)15;
  void *p = arena + arena_at;
  arena_at += n;
  if (arena_at > ARENA) { printf("behindtest: too little memory\n"); exit(1); }
  return p;
}
void *pcmalloc(long n) { return memset(y_malloc(n), 0, n); }
static char *y_strdup(const char *s) { return strcpy(y_malloc(strlen(s) + 1), s); }
void *rawsd;

#define read y_read
#define write y_write
#define fopen y_fopen
#define fclose y_fclose
#define fsync t_fsync
#define malloc y_malloc
#define strdup y_strdup
#define free(p) ((void)(p))
#define WB_POINT() point()
#ifndef IDE_C
#define IDE_C "../ide.c"
#endif
#include IDE_C
#undef read
#undef write
#undef fopen
#undef fclose
#undef malloc
#undef free
#undef strdup

// ---- what must be
static const int kSectors[2] = {64 * 66 + 21, 64 * 20 + 3};
#define BYTES(d) (kSectors[d] * 512u)
static uint8_t *now[2], *card[2], *disk;   // (as the guest has them; as the card has them after `carded` writes)
typedef struct { int d; uint32_t sector, n; uint8_t *data; } Write;
#define WRITES 1024
static Write *taken;
static uint32_t taken_n, carded;
typedef struct { uint32_t id; uint8_t *was; } Point;
#define POINTS 12
static volatile int at_once;   // (a write under way: not in the queue yet if that has in_before still)
static volatile uint32_t in_before;
static unsigned long sessions, reads, lost_reads, kept_points, waited, queued, most_waiting, refused, left_over, backs, fits, torn, flushes, whole_ends;
static void must(int ok, const char *what) {
  if (!ok) { printf("behindtest: WRONG: %s (session %lu, %lu writes, %lu cuts, %lu + %lu errors)\n", what, sessions, writes, cuts, fails, ifails); exit(1); }
}
static void whole(int d) {
  FILE *f = fopen(kName[d], "rb");
  const size_t n = f ? fread(disk, 1, BYTES(d), f) : 0;
  if (n != BYTES(d)) { printf("behindtest: no image\n"); exit(1); }
  fclose(f);
}
// the images are `card` after the first n writes, and the next one half done if `half`; they are what the guest finds from now on
static void cards_are(uint32_t n, int half, const char *what) {
  must(n >= carded && n <= taken_n, "writes that were counted");
  for (; carded < n; carded++) memcpy(card[taken[carded].d] + taken[carded].sector * 512, taken[carded].data, taken[carded].n * 512);
  for (int d = 0; d < 2; d++) {
    whole(d);
    if (half && n < taken_n && taken[n].d == d) {
      const Write *w = &taken[n];
      int some = 0;
      for (uint32_t i = 0; i < w->n; i++)
        if (memcmp(card[d] + (w->sector + i) * 512, disk + (w->sector + i) * 512, 512)) {
          must(!memcmp(w->data + i * 512, disk + (w->sector + i) * 512, 512), "a sector that is neither old nor new");
          memcpy(card[d] + (w->sector + i) * 512, w->data + i * 512, 512);
          some = 1;
        }
      torn += some;
    }
    must(!memcmp(card[d], disk, BYTES(d)), what);
  }
}
static void begin_again(void) {   // (the guest has what the card has)
  for (uint32_t i = 0; i < taken_n; i++) free(taken[i].data);
  taken_n = carded = 0;
  for (int d = 0; d < 2; d++) memcpy(now[d], card[d], BYTES(d));
}

// ---- the other thread
static uint32_t *other_stack;
static volatile int other_stop;
static void other_thread(void) {
  for (;;) {
    while (!other_stop) {
      if (!ide_behind_work()) {
        nap();
        if (rnd(50) == 0) ide_behind_again();
      }
      point();
    }
    other_lives = 0;
    who = 0;
    co_switch(&co_sp[1], &co_sp[0]);
  }
}
static void other_start(void) {
  uint32_t *sp = other_stack + 16384 - 28;
  memset(sp, 0, 28 * 4);
  sp[0] = (uint32_t)other_thread;
  co_sp[1] = sp;
  other_stop = 0;
  other_lives = 1;
  who = 0;
}
static void other_join(void) {
  other_stop = 1;
  while (other_lives) change_over();
}

// ---- each disk, with its DiskUndo
static struct {
  DiskUndo *volatile du;
  volatile int going_back;
  volatile uint32_t back_id;
  volatile uint32_t known[2];   // the points there are,
  volatile int sure;            // for certain
  Point points[POINTS];
} D[2];
static const uint8_t *point_was(int d, uint32_t id) {
  for (int i = 0; i < POINTS; i++)
    if (D[d].points[i].id == id) return D[d].points[i].was;
  return NULL;
}
static int is_point(int d, uint32_t id, const uint8_t *image) {
  const uint8_t *was = point_was(d, id);
  return was && !memcmp(image, was, BYTES(d));
}
static void disk_is(int d) {   // (the card's image is another one now, by a way back)
  memcpy(card[d], disk, BYTES(d));
  memcpy(now[d], disk, BYTES(d));
}

int main(void) {
  arena = malloc(ARENA);
  disk = malloc(BYTES(0));
  other_stack = malloc(65536);
  taken = malloc(WRITES * sizeof(Write));
  FILE *c = fopen("behindtest.cfg", "r");
  long seed = 1, rounds = 200;
  if (c) { fscanf(c, "%ld %ld", &seed, &rounds); fclose(c); }
  rnd_state = seed * 2654435761u | 1;
  for (int d = 0; d < 2; d++) {
    for (int i = 0; i < POINTS; i++) D[d].points[i].was = malloc(BYTES(d));
    now[d] = malloc(BYTES(d));
    card[d] = malloc(BYTES(d));
    for (uint32_t i = 0; i < BYTES(d) / 4; i++) ((uint32_t *)card[d])[i] = rnd(0);
    FILE *f = fopen(kName[d], "wb");
    fwrite(card[d], 1, BYTES(d), f);
    fclose(f);
  }
  begin_again();
  remove("behind0.img.old");
  remove("behind1.img.old");
  static uint32_t next_point = 2;
  static volatile unsigned long fails_then, rfails_then, no_opens_then;    // (when the session began)
#define LOST_MAYBE (fails != fails_then || (rfails != rfails_then && no_opens != no_opens_then))   /* (the old pieces can't be read or written) */
  for (volatile long round = 0; round < rounds; round++) {
    if (setjmp(power)) {   // the power is back
      other_lives = 0;
      who = 0;
      idead = iwrites_fd[0] = iwrites_fd[1] = -1;
      memset(reads_fd, 0, sizeof(reads_fd));
      for (int d = 0; d < 2; d++) D[d].sure = D[d].sure && !D[d].going_back && !LOST_MAYBE;
      if (!D[0].going_back && !D[1].going_back) cards_are(taken_n - (at_once && wb.in == in_before) - (wb.in - wb.out), 1, "the images after a power cut");
      begin_again();
      memset(&wb, 0, sizeof(wb));
      continue;
    }
    sessions++;
    at_once = 0;
    cut = rnd(3) == 0 ? -1 : (long)rnd(rnd(4) ? 400 : 20);
    fail = rnd(5) ? -1 : (long)rnd(rnd(3) ? 120 : 8);
    fail_more = rnd(3) ? (long)rnd(6) : 1000000;
    failing = 0;
    ifail = rnd(4) ? -1 : (long)rnd(60);
    ifail_more = rnd(3) ? (long)rnd(8) : 1000000;
    ifailing = 0;
    rfail = rnd(4) ? -1 : (long)rnd(200);
    no_open = 0;
    may_fail[0] = may_fail[1] = 0;
    for (int i = 0; i < 2; i++) seldom[i] = 1 + rnd(rnd(2) ? 4 : rnd(2) ? 60 : 1000);
    const unsigned long ifailed = ifails;
    fails_then = fails;
    rfails_then = rfails;
    no_opens_then = no_opens;
    memset(&wb, 0, sizeof(wb));
    arena_at = 0;
    int records = 1;
    for (int d = 0; d < 2; d++) {
      D[d].du = du_open(kName[d], rnd(0), 1u << 30);
      if (D[d].du && !du_half_way(D[d].du)) continue;
      must(fails != fails_then, "du_open");
      records = 0;
    }
    if (!records) {
      for (int d = 0; d < 2; d++) {
        if (D[d].du) du_close(D[d].du);
        D[d].sure = 0;
      }
      if (!D[0].going_back && !D[1].going_back) {   // (this session keeps no record)
        cut = -1;
        for (int d = 0; d < 2; d++) must(du_forget(kName[d]) <= 0, "du_forget");
      }
      continue;
    }
    for (int d = 0; d < 2; d++)
      if (D[d].going_back) {   // (begun before: finished, or never begun)
        whole(d);
        if (memcmp(disk, now[d], BYTES(d))) {
          must(is_point(d, D[d].back_id, disk), "a way back finished later");
          disk_is(d);
        }
        D[d].going_back = 0;
      }
    cards_are(0, 0, "the images at a session's begin");
    int half = 0;
    for (int d = 0; d < 2 && !half; d++) {
      DiskUndo *const du = D[d].du;
      for (int p = DU_NEWEST; p <= DU_OLDER; p++) {
        if (D[d].sure && fails == fails_then) must(du_point(du, p) == D[d].known[p], "a point that was lost"), kept_points++;
        if (du_point(du, p) && !du_pieces(du, p)) {
          must(is_point(d, du_point(du, p), now[d]), "a point that the image isn't at");
          fits++;
        }
      }
      const int p = rnd(2);
      if (rnd(3) == 0 && du_point(du, p)) {
        D[d].back_id = du_point(du, p);
        D[d].going_back = 1;
        if (du_go_back(du, p)) {
          must(fails != fails_then, "du_go_back");
          D[d].sure = 0;
          half = du_half_way(du);
          if (half) break;
        } else {
          whole(d);
          must(is_point(d, D[d].back_id, disk), "the image at the point again");
          disk_is(d);
          backs++;
          for (int i = 0; i < 2; i++) D[d].known[i] = du_point(du, i);
        }
        D[d].going_back = 0;
      }
    }
    if (half) {
      for (int d = 0; d < 2; d++) du_close(D[d].du), D[d].sure = 0;
      continue;
    }
    // (the second disk on the first one's interface, whose writes don't wait, or on another)
    IDEIFState *const ide = ide_allocate(14, NULL, NULL), *const ide2 = rnd(2) ? ide : ide_allocate(15, NULL, NULL);
    ide_attach(ide, 0, kImage);
    ide_attach(ide2, ide2 == ide, kImage2);
    BlockDevice *const disks[2] = {ide->drives[0]->bs, ide2->drives[ide2 == ide]->bs};
    must(ide_set_undo(ide, 0, D[0].du) == 0 && ide_set_undo(ide2, ide2 == ide, D[1].du) == 0, "ide_set_undo");
    const int behind = rnd(8) != 0;
    if (ide2 == ide || !behind) iwrites_fd[1] = -1;   // (it doesn't fail: one that is written at once may be half done then, as ever)
    if (behind) {
      must(ide_behind_start(wake, nap) == 0, "ide_behind_start");
      may_fail[0] = 1;
      may_fail[1] = ide2 != ide;
      other_start();
    } else {
      ifail = -1;
      fail = -1;
    }
    uint32_t records_then[2];
    for (int d = 0; d < 2; d++) records_then[d] = du_point(D[d].du, DU_SHUTDOWN) ? du_pieces(D[d].du, DU_SHUTDOWN) : ~0u;
    static uint8_t buf[256 * 512];
    uint32_t near = 0;
    const int small = rnd(4) == 0;
    for (int k = rnd(small ? 1000 : 200); k > 0 && taken_n < WRITES - 1; k--) {
      const int d = rnd(3) == 0, last = kSectors[d];
      const uint32_t n = 1 + rnd(small ? 2 : rnd(3) ? 9 : rnd(8) ? 128 : 256);
      uint32_t s = rnd(3) ? near + rnd(64) : rnd(last);
      if (s + n > last) s = last - n;
      near = s;
      BlockDevice *const bs = disks[d];
      const int waits = may_fail[d];
      if (rnd(3) && !small) {
        memset(buf, 0xee, n * 512);
        if (bs->read_async(bs, s, buf, n, NULL, NULL)) must(rfails != rfails_then && no_opens != no_opens_then, "a read that failed"), lost_reads++;
        else must(!memcmp(buf, now[d] + s * 512, n * 512), "a read");
        reads++;
      } else {
        Write *const w = &taken[taken_n];
        *w = (Write){d, s, n, malloc(n * 512)};
        for (uint32_t i = 0; i < n * 128; i++) ((uint32_t *)w->data)[i] = rnd(0);
        taken_n++;
        at_once = 1;
        in_before = wb.in;
        const int r = bs->write_async(bs, s, w->data, n, NULL, NULL);
        at_once = 0;
        if (r) {
          must(LOST_MAYBE || ifails != ifailed, "a write that was refused");
          free(taken[--taken_n].data);
          refused++;
        } else {
          memcpy(now[d] + s * 512, w->data, n * 512);
          if (waits) {
            waited += wb.in - wb.out, queued++;
            if (wb.in - wb.out > most_waiting) most_waiting = wb.in - wb.out;
          } else if (rnd(8) == 0) must(wb.in == wb.out, "writes before one that doesn't wait"), cards_are(taken_n, 0, "an image after a write");
        }
      }
      if (behind && rnd(60) == 0) {
        const int r = ide_behind_flush();
        must(r == 0 || LOST_MAYBE || ifails != ifailed, "ide_behind_flush");
        if (r == 0) {
          must(wb.in == wb.out, "writes that wait after a flush");
          cards_are(taken_n, 0, "the images after a flush");
          flushes++;
        }
      }
      point();
    }
    // its end
    int left = 0;
    if (behind) {
      other_join();
      const int works = rnd(2);
      if (works) { ifail = fail = rfail = -1; ifailing = failing = no_open = 0; }   // (the card works again)
      left = ide_behind_end();
      must(!left || !works, "writes left over, and the card works");
      must(left == 0 || LOST_MAYBE || ifails != ifailed, "writes left over");
      must(left == wb.in - wb.out, "how many were left over");
      left_over += left;
    }
    cards_are(taken_n - left, left != 0, "the images at a session's end");
    for (int d = 0; d < 2; d++) {
      DiskUndo *const du = D[d].du;
      if (!LOST_MAYBE && records_then[d] != ~0u) must(du_pieces(du, DU_SHUTDOWN) - records_then[d] <= (kSectors[d] + 63) / 64, "a piece recorded again and again");
      du_syncing(du);
      const int synced = ide_sync(d ? ide2 : ide, d && ide2 == ide) == 0;
      int left_d = 0;
      for (uint32_t i = taken_n - left; i < taken_n; i++) left_d += taken[i].d == d;
      must(synced == (left_d == 0) || fails != fails_then || ifails != ifailed, "ide_sync");
      must(!synced || !left_d, "ide_sync, with writes left over");
      du_synced(du);
      if (synced && rnd(4)) {
        Point last = D[d].points[POINTS - 1];
        memmove(D[d].points + 1, D[d].points, sizeof(Point) * (POINTS - 1));
        last.id = next_point++;
        memcpy(last.was, card[d], BYTES(d));
        D[d].points[0] = last;
        D[d].sure = 0;   // (if the power goes now: the old ones or the new ones)
        du_snapshot(du, last.id, 0);
        whole_ends++;
        for (int i = 0; i < 2; i++) D[d].known[i] = du_point(du, i);
        D[d].sure = 1;
      }
      D[d].sure = D[d].sure && !LOST_MAYBE;
      BlockDeviceFile *const bf = disks[d]->opaque;
      y_fclose(bf->f);
      y_fclose(bf->fr);
      if (bf->fo) y_fclose(bf->fo);
      if (synced) du_close(du);
      else du_cut_off(du);
    }
    cut = -1;
    begin_again();
  }
  printf("behindtest: seed %ld fine: %lu sessions, %lu reads (%lu failed), %lu writes of files, %lu power cuts (%lu in a write to an image), "
         "%lu + %lu + %lu errors, %lu files not opened; %lu writes refused, %lu left over at an end; %.1f waited on average, %lu at most, the CPU "
         "had to nap %lu times; the threads changed over %lu times; %lu flushes; %lu points made, %lu compared, %lu still there, %lu times back\n",
         seed, sessions, reads, lost_reads, writes, cuts, torn, fails, ifails, rfails, no_opens, refused, left_over, (double)waited / (queued ? queued : 1),
         most_waiting, naps, turns, flushes, whole_ends, fits, kept_points, backs);
  return 0;
}
