// diskundo.c under QEMU: random writes, points, ways back and ends of sessions, and the power gone in the middle of any write (a
// part of its sectors done) or before any sync; the image compared with plain copies of what it was at each point.
#include <fcntl.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "diskundo.h"

#define SECTORS (64 * 66 + 21)   // (its last piece is a part of one)
#define BYTES (SECTORS * 512)
static const char *const kImage = "undo.img";

static uint32_t rnd_state = 1;
static uint32_t rnd(uint32_t n) {
  rnd_state ^= rnd_state << 13;
  rnd_state ^= rnd_state >> 17;
  rnd_state ^= rnd_state << 5;
  return n ? rnd_state % n : rnd_state;
}

// ---- the files: a power cut after `cut` more writes and syncs (-1: none); the image's time changes when it's synced or closed
static jmp_buf power;
static long cut = -1;
static int fds[16], fd_dirty[16], fd_image[16];
static long image_time = 1600000000, clock_now = 1600000000;   // (FAT's times: 2 s)
time_t t_time(time_t *t) { return clock_now; }
static unsigned long writes, cuts;
static void lights_out(void) {
  for (int i = 0; i < 16; i++)
    if (fds[i]) { close(fds[i] - 1); fds[i] = 0; }
  cut = -1;
  cuts++;
  longjmp(power, 1);
}
int t_open(const char *path, int flags, ...) {
  const int fd = open(path, flags, 0666);
  if (fd < 0) return fd;
  for (int i = 0; i < 16; i++)
    if (!fds[i]) {
      fds[i] = fd + 1;
      fd_dirty[i] = 0;
      fd_image[i] = !strcmp(path, kImage);
      return fd;
    }
  printf("undotest: files left open\n");
  exit(1);
}
static int slot(int fd) {
  for (int i = 0; i < 16; i++)
    if (fds[i] == fd + 1) return i;
  printf("undotest: no such file\n");
  exit(1);
}
ssize_t t_write(int fd, const void *buf, size_t size) {
  writes++;
  if (rnd(20) == 0) clock_now++;
  fd_dirty[slot(fd)] = 1;
  if (cut >= 0 && cut-- == 0) {
    const size_t part = rnd(size / 512 + 1) * 512;
    if (part) write(fd, buf, part);
    lights_out();
  }
  return write(fd, buf, size);
}
int t_fsync(int fd) {
  const int i = slot(fd);
  if (cut >= 0 && cut-- == 0) {
    if (rnd(2) && fd_dirty[i] && fd_image[i]) image_time = clock_now & ~1;   // (just done)
    lights_out();
  }
  if (fd_dirty[i] && fd_image[i]) image_time = clock_now & ~1;
  fd_dirty[i] = 0;
  return 0;
}
int t_close(int fd) {
  t_fsync(fd);
  fds[slot(fd)] = 0;
  return close(fd);
}
int t_stat(const char *path, struct stat *st) {
  FILE *f = fopen(path, "rb");
  if (!f) return -1;
  memset(st, 0, sizeof *st);
  fseek(f, 0, SEEK_END);
  st->st_size = ftell(f);
  st->st_mtime = image_time;
  fclose(f);
  return 0;
}

// ---- the copies
static uint8_t *now, *disk;
static struct { uint32_t id; uint8_t *was; } copies[4];   // (DU_POINTS' order; 3: a snapshot being made)
static void whole(uint8_t *to) {
  FILE *f = fopen(kImage, "rb");
  if (!f || fread(to, 1, BYTES, f) != BYTES) { printf("undotest: no image\n"); exit(1); }
  fclose(f);
}
static void must(int ok, const char *what) {
  if (!ok) { printf("undotest: WRONG: %s (after %lu writes, %lu cuts)\n", what, writes, cuts); exit(1); }
}

static DiskUndo *du;
static int image_fd;
static int reader(void *user, uint64_t sector, uint8_t *buf, int n) {
  return lseek(image_fd, sector * 512, SEEK_SET) < 0 || read(image_fd, buf, n * 512) != n * 512;
}
static uint32_t next_id = 10;
static struct { uint32_t sector, n; } writing;   // (the image's write that may be torn)

int main(void) {
  now = malloc(BYTES);
  disk = malloc(BYTES);
  for (int i = 0; i < 4; i++) copies[i].was = malloc(BYTES);
  FILE *c = fopen("undotest.cfg", "r");
  long seed = 1, rounds = 200;
  if (c) { fscanf(c, "%ld %ld", &seed, &rounds); fclose(c); }
  rnd_state = seed * 2654435761u | 1;
  for (int i = 0; i < BYTES / 4; i++) ((uint32_t *)now)[i] = rnd(0);
  FILE *f = fopen(kImage, "wb");
  fwrite(now, 1, BYTES, f);
  fclose(f);
  remove("undo.img.old");
  // (what its clusters had before: another image's file, say. Here: nothing)
  copies[DU_SHUTDOWN].id = 1;
  memcpy(copies[DU_SHUTDOWN].was, now, BYTES);
  static unsigned long backs[3], full, finished, foreign, sessions, torn;
  static volatile int back_to = -1;        // (a way back begun)
  static volatile int pending = 0;         // (1: a shutdown, 2: a snapshot, being written into the header; 3: the snapshots dropped)
  static volatile int ended = 1;           // how the last session did: 1 closed, 0 cut off, -1 while it was opened or closed (either)
  for (volatile long round = 0; round < rounds; round++) {
    if (setjmp(power)) {   // the power is back
      whole(disk);
      if (writing.n) {   // (its sectors: old or new, each)
        for (uint32_t s = writing.sector; s < writing.sector + writing.n; s++) memcpy(now + s * 512, disk + s * 512, 512);
        writing.n = 0;
        torn++;
      }
      if (back_to < 0) must(!memcmp(disk, now, BYTES), "the image after a power cut");
      continue;
    }
    cut = rnd(3) ? (long)rnd(rnd(4) ? 60 : 8) : -1;
    // now and then somebody else changes the image between the sessions
    if (back_to < 0 && !pending && rnd(25) == 0) {
      const uint32_t s = rnd(SECTORS);
      f = fopen(kImage, "r+b");
      fseek(f, s * 512, SEEK_SET);
      now[s * 512] ^= 1;
      fwrite(now + s * 512, 1, 512, f);
      fclose(f);
      clock_now += 60;
      image_time = clock_now & ~1;
      copies[0].id = copies[1].id = 0;
      copies[2].id = 1;
      memcpy(copies[2].was, now, BYTES);
      foreign++;
      ended = 1;
      cut = -1;
    }
    const int last = ended;
    if (last == 1) ended = -1;
    const uint64_t most = rnd(8) ? 1u << 30 : 6u << 20;
    du = du_open(kImage, rnd(0), most);
    must(du != NULL, "du_open");
    sessions++;
    whole(disk);
    if (back_to >= 0) {
      // begun when the power went: all of it, or nothing (not even begun)
      if (memcmp(disk, copies[back_to].was, BYTES)) {
        must(!memcmp(disk, now, BYTES), "a way back finished by du_open");
      } else {
        finished++;
        memcpy(now, disk, BYTES);
        if (!du_point(du, back_to == DU_OLDER ? DU_NEWEST : back_to) || (back_to != DU_NEWEST && du_point(du, back_to == DU_OLDER ? DU_OLDER : DU_NEWEST)))
          must(du_pieces(du, back_to) == 0, "nothing left to go back");   // (nothing was different, or not begun)
        else if (back_to != DU_NEWEST) {
          if (back_to == DU_OLDER) { uint8_t *p = copies[0].was; copies[0] = copies[1]; copies[1].was = p; copies[1].id = 0; }
          else copies[0].id = copies[1].id = 0;
        }
      }
      back_to = -1;
    }
    must(!memcmp(disk, now, BYTES), "the image at a session's begin");
    if (pending) {   // either is right
      if (pending == 1 && !du_point(du, DU_NEWEST) && du_point(du, DU_SHUTDOWN) == 1 && du_pieces(du, DU_SHUTDOWN) == 0) {
        copies[0].id = copies[1].id = 0;
        copies[2].id = 1;
        memcpy(copies[2].was, now, BYTES);
      } else if (pending == 2 && du_point(du, DU_NEWEST) == copies[3].id) {
        uint8_t *p = copies[1].was;
        const int anew = du_point(du, DU_SHUTDOWN) == 0 && copies[2].id;
        copies[1] = copies[0]; copies[0] = copies[3]; copies[3].was = p;
        if (anew) copies[2].id = copies[1].id = 0;
      } else if (pending == 3 && !du_point(du, DU_NEWEST)) {
        copies[0].id = copies[1].id = 0;
      } else if (pending == 4 && !du_point(du, DU_NEWEST) && !du_point(du, DU_SHUTDOWN)) {
        copies[0].id = copies[1].id = copies[2].id = 0;
      }
      pending = 0;
    }
    must(last < 0 || du_was_closed(du) == last, "how the last session ended");
    ended = 0;
    for (int i = 0; i < DU_POINTS; i++) must(du_point(du, i) == copies[i].id, "the points");
    // a way back?
    if (rnd(3) == 0) {
      const int p = rnd(DU_POINTS);
      if (copies[p].id) {
        back_to = p;
        must(du_go_back(du, p) == 0, "du_go_back");
        back_to = -1;
        whole(disk);
        must(!memcmp(disk, copies[p].was, BYTES), "the image after a way back");
        memcpy(now, disk, BYTES);
        if (p == DU_OLDER) { uint8_t *q = copies[0].was; copies[0] = copies[1]; copies[1].was = q; copies[1].id = 0; }
        if (p == DU_SHUTDOWN) copies[0].id = copies[1].id = 0;
        for (int i = 0; i < DU_POINTS; i++) must(du_point(du, i) == copies[i].id, "the points after a way back");
        backs[p]++;
      }
    } else if (rnd(6) == 0) {
      pending = 3;
      du_drop_snapshots(du);
      copies[0].id = copies[1].id = 0;
      pending = 0;
    }
    // the session's writes
    image_fd = t_open(kImage, O_RDWR);
    du_reader(du, reader, NULL);
    for (int k = rnd(40); k > 0; k--) {
      const uint32_t n = 1 + rnd(rnd(4) ? 16 : 128), s = rnd(rnd(3) ? 1200 : SECTORS - n);
      static uint8_t data[128 * 512];
      for (uint32_t i = 0; i < n * 128; i++) ((uint32_t *)data)[i] = rnd(0);
      pending = 4;
      if (du_before_write(du, s, n)) {   // (the file has all it may: no point any more)
        must(most == 6u << 20, "du_before_write");
        for (int i = 0; i < DU_POINTS; i++) {
          must(du_point(du, i) == 0, "a point without its pieces");
          copies[i].id = 0;
        }
        full++;
      }
      pending = 0;
      lseek(image_fd, s * 512, SEEK_SET);
      writing.sector = s;
      writing.n = n;
      t_write(image_fd, data, n * 512);
      writing.n = 0;
      memcpy(now + s * 512, data, n * 512);
    }
    // its end: Windows' shutdown, a snapshot, or neither
    du_syncing(du);
    t_fsync(image_fd);
    du_synced(du);
    const int end = rnd(5);
    if (end == 0) {
      pending = 1;
      du_shut_down(du);
      pending = 0;
      copies[0].id = copies[1].id = 0;
      copies[2].id = 1;
      memcpy(copies[2].was, now, BYTES);
    } else if (end < 4) {
      copies[3].id = next_id++;
      memcpy(copies[3].was, now, BYTES);
      pending = 2;
      du_snapshot(du, copies[3].id);
      pending = 0;
      uint8_t *p = copies[1].was;
      const int anew = !du_point(du, DU_SHUTDOWN) && copies[2].id;
      copies[1] = copies[0]; copies[0] = copies[3]; copies[3].was = p;
      if (!du_point(du, DU_OLDER)) copies[1].id = 0;
      if (anew) copies[2].id = 0;
    }
    t_close(image_fd);
    ended = -1;
    du_close(du);
    ended = 1;
    cut = -1;
  }
  printf("undotest: seed %ld fine: %lu sessions, %lu writes, %lu power cuts (%lu in a write to the image), %lu times others' changes; "
         "back to the newest %lu, the older %lu, the shutdown %lu, %lu begun and finished later; %lu writes with a full file\n",
         seed, sessions, writes, cuts, torn, foreign, backs[0], backs[1], backs[2], finished, full);
  return 0;
}
