// diskundo.c under QEMU: random writes, points, ways back and ends of sessions; the power gone in the middle of any write (a part
// of its sectors done) or before any sync; a card that takes no more writes, once or for the rest of a session; an image changed by
// others, with another time or the same. The image is compared with plain copies of what it was at each point.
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

// ---- the files. The power goes after `cut` more writes and syncs (-1: it stays); the image's time changes when it's synced or
// closed; and the file of old pieces can fail: after `fail` more of its writes and syncs, one handle for good (as FatFs does it)
// or, with fail_all, every one until the next session
static jmp_buf power;
static long cut = -1, fail = -1;
static int fail_all, failing;
static int fds[16], fd_dirty[16], fd_image[16], fd_dead[16];
static long image_time = 1600000000, clock_now = 1600000000;   // (FAT's times: 2 s)
time_t t_time(time_t *t) { return clock_now; }
static unsigned long writes, cuts, fails;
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
      fd_dirty[i] = fd_dead[i] = 0;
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
static int fails_now(int i) {
  if (fd_image[i]) return 0;
  if (fail >= 0 && fail-- == 0) {
    fd_dead[i] = 1;
    failing = fail_all;
    fails++;
  }
  return fd_dead[i] || failing;
}
ssize_t t_write(int fd, const void *buf, size_t size) {
  const int i = slot(fd);
  writes++;
  if (rnd(20) == 0) clock_now++;
  if (cut >= 0 && cut-- == 0) {
    const size_t part = rnd(size / 512 + 1) * 512;
    if (part && !fd_dead[i]) write(fd, buf, part);
    lights_out();
  }
  if (fails_now(i)) {
    const size_t part = rnd(size / 512 + 1) * 512;   // (some of it may be there)
    if (part && !fd_dead[i]) write(fd, buf, part);
    return -1;
  }
  fd_dirty[i] = 1;
  return write(fd, buf, size);
}
int t_fsync(int fd) {
  const int i = slot(fd);
  if (cut >= 0 && cut-- == 0) {
    if (rnd(2) && fd_dirty[i] && fd_image[i]) image_time = clock_now & ~1;   // (just done)
    lights_out();
  }
  if (fails_now(i)) return -1;
  if (fd_dirty[i] && fd_image[i]) image_time = clock_now & ~1;
  fd_dirty[i] = 0;
  return 0;
}
int t_close(int fd) {
  const int i = slot(fd);
  if (fd_dirty[i] && fd_image[i]) t_fsync(fd);
  fds[i] = 0;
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

// ---- what must be: the image, and what it was at each point there may be
static uint8_t *now, *disk;
#define KEPT 16
static struct { uint32_t id; uint8_t *was; } kept[KEPT];        // the last sessions' ends, by their ids
static struct { int there; uint8_t *was; } shut[KEPT];          // where Windows was shut down: the last time; before, if that may have failed
static void whole(uint8_t *to) {
  FILE *f = fopen(kImage, "rb");
  if (!f || fread(to, 1, BYTES, f) != BYTES) { printf("undotest: no image\n"); exit(1); }
  fclose(f);
}
static void must(int ok, const char *what) {
  if (!ok) { printf("undotest: WRONG: %s (after %lu writes, %lu cuts, %lu errors)\n", what, writes, cuts, fails); exit(1); }
}
static void keep(uint32_t id, const uint8_t *was) {
  uint8_t *p = kept[KEPT - 1].was;
  for (int i = KEPT - 1; i > 0; i--) kept[i] = kept[i - 1];
  kept[0].id = id;
  kept[0].was = p;
  memcpy(p, was, BYTES);
}
static void shut_now(void) {
  uint8_t *p = shut[KEPT - 1].was;
  for (int i = KEPT - 1; i > 0; i--) shut[i] = shut[i - 1];
  shut[0].there = 1;
  shut[0].was = p;
  memcpy(p, now, BYTES);
}
static void only_this_shutdown(void) {
  for (int i = 1; i < KEPT; i++) shut[i].there = 0;
}
// is the image `at` what the point says it was?
static int is_point(const uint8_t *at, int point, uint32_t id) {
  if (point == DU_SHUTDOWN) {
    for (int i = 0; i < KEPT; i++)
      if (shut[i].there && !memcmp(at, shut[i].was, BYTES)) return 1;
    return 0;
  }
  for (int i = 0; i < KEPT; i++)
    if (kept[i].id == id) return !memcmp(at, kept[i].was, BYTES);
  return 0;
}

static DiskUndo *volatile du;
static int image_fd;
static int reader(void *user, uint64_t sector, uint8_t *buf, int n) {
  return lseek(image_fd, sector * 512, SEEK_SET) < 0 || read(image_fd, buf, n * 512) != n * 512;
}
static uint32_t next_id = 10;
static struct { uint32_t sector, n; } writing;   // (the image's write that may be torn)
static void change(uint32_t s) {                  // (by others: a sector, no record)
  FILE *f = fopen(kImage, "r+b");
  fseek(f, s * 512, SEEK_SET);
  now[s * 512 + rnd(512)] ^= 1 + rnd(255);
  fwrite(now + s * 512, 1, 512, f);
  fclose(f);
}

int main(void) {
  now = malloc(BYTES);
  disk = malloc(BYTES);
  for (int i = 0; i < KEPT; i++) kept[i].was = malloc(BYTES);
  for (int i = 0; i < KEPT; i++) shut[i].was = malloc(BYTES);
  FILE *c = fopen("undotest.cfg", "r");
  long seed = 1, rounds = 200;
  if (c) { fscanf(c, "%ld %ld", &seed, &rounds); fclose(c); }
  rnd_state = seed * 2654435761u | 1;
  for (int i = 0; i < BYTES / 4; i++) ((uint32_t *)now)[i] = rnd(0);
  FILE *f = fopen(kImage, "wb");
  fwrite(now, 1, BYTES, f);
  fclose(f);
  remove("undo.img.old");
  static unsigned long backs[3], anew, full, finished, foreign, sessions, torn, unkept, refused, fits;
  static volatile uint32_t points[DU_POINTS] = {0, 0, 1};
  static volatile int sure = 1;            // the points are those, for certain: no power cut and no error since they were seen
  static volatile int back_to = -1;        // a way back begun, and its point's id
  static volatile uint32_t back_id;
  static volatile int ended = 1;           // how the last session did: 1 closed, 0 cut off, -1 either
  static volatile int others = 0;          // the image was changed by others: no point may be left
  shut_now();
  for (volatile long round = 0; round < rounds; round++) {
    if (setjmp(power)) {   // the power is back
      sure = 0;
      whole(disk);
      if (writing.n) {   // (its sectors: old or new, each)
        for (uint32_t s = writing.sector; s < writing.sector + writing.n; s++) memcpy(now + s * 512, disk + s * 512, 512);
        writing.n = 0;
        torn++;
      }
      if (back_to < 0) must(!memcmp(disk, now, BYTES), "the image after a power cut");
      continue;
    }
    cut = rnd(3) == 0 ? -1 : (long)rnd(rnd(4) ? 90 : 12);
    fail = rnd(5) ? -1 : (long)rnd(rnd(3) ? 60 : 8);
    fail_all = rnd(2);
    failing = 0;
    const unsigned long failed = fails;
    // now and then somebody else changes the image between the sessions, or a session keeps nothing
    if (back_to < 0 && rnd(12) == 0) {
      const long c = cut;
      cut = -1;
      if (rnd(2)) {
        clock_now += 60;
        change(rnd(SECTORS));
        image_time = clock_now & ~1;
        others = 1;
        foreign++;
      } else if (rnd(2) && ended == 1) {   // (its time the same by chance: seen if it's in the first 1 MB)
        change(rnd(2048));
        others = 1;
        foreign++;
      } else {
        const int r = du_forget(kImage);
        must(r <= 0, "du_forget");
        if (r == 0) {
          change(rnd(SECTORS));
          others = 1;
          unkept++;
        }
        sure = 0;
      }
      cut = c;
    }
    const int last = ended;
    if (last == 1) ended = -1;
    const uint64_t most = rnd(8) ? 1u << 30 : 6u << 20;
    du = du_open(kImage, rnd(0), most);
    must(du != NULL || fails != failed, "du_open");
    if (!du) {   // (an error: then this session has no record, or isn't)
      sure = 0;
      ended = -1;
      continue;
    }
    sessions++;
    if (du_half_way(du)) {
      must(back_to >= 0 && fails != failed, "half way");
      du_close(du);
      sure = 0;
      continue;
    }
    whole(disk);
    if (back_to >= 0) {   // begun when the power went or the card failed: all of it, or nothing (not even begun)
      if (memcmp(disk, now, BYTES)) {
        must(is_point(disk, back_to, back_id), "a way back finished by du_open");
        memcpy(now, disk, BYTES);
        finished++;
      }
      back_to = -1;
    }
    must(!memcmp(disk, now, BYTES), "the image at a session's begin");
    if (others) {
      must(!du_point(du, DU_NEWEST) && !du_point(du, DU_OLDER) && du_point(du, DU_SHUTDOWN) == 1 && !du_pieces(du, DU_SHUTDOWN), "points of an image that others changed");
      shut_now();
      only_this_shutdown();
      others = 0;
      sure = 0;
    } else if (sure && fails == failed) {
      for (int i = 0; i < DU_POINTS; i++) must(du_point(du, i) == points[i], "the points");
      must(last < 0 || du_was_closed(du) == last, "how the last session ended");
    }
    ended = 0;
    // THE rule: a point the image didn't change since is what the image is
    for (int i = 0; i < DU_POINTS; i++)
      if (du_point(du, i) && !du_pieces(du, i)) {
        if (i == DU_SHUTDOWN && !sure && !du_point(du, DU_NEWEST) && !du_point(du, DU_OLDER) && !is_point(now, i, 1)) {
          shut_now();   // (its file couldn't tell any more what the image was: it begins anew, with the image as it's found)
          only_this_shutdown();
          anew++;
        }
        must(is_point(now, i, du_point(du, i)), "a point that the image isn't at");
        fits++;
      }
    // a way back?
    if (rnd(3) == 0) {
      const int p = rnd(DU_POINTS);
      if (du_point(du, p)) {
        back_id = du_point(du, p);
        back_to = p;
        if (du_go_back(du, p)) {
          must(fails != failed, "du_go_back");
          if (du_half_way(du)) {   // (the next session finishes it)
            du_close(du);
            sure = 0;
            continue;
          }
          back_to = -1;
          whole(disk);
          must(!memcmp(disk, now, BYTES), "the image after a way back that wasn't begun");
        } else {
          back_to = -1;
          whole(disk);
          must(is_point(disk, p, back_id), "the image after a way back");
          memcpy(now, disk, BYTES);
          must(du_point(du, p == DU_OLDER ? DU_NEWEST : p) == back_id && !du_pieces(du, p == DU_OLDER ? DU_NEWEST : p), "the point after a way back");
          must(p == DU_NEWEST || !du_point(du, DU_OLDER), "a later point");
          backs[p]++;
        }
      }
    }
    // the session's writes
    image_fd = t_open(kImage, O_RDWR);
    du_reader(du, reader, NULL);
    const int syncs = rnd(4) == 0;
    for (int k = rnd(40); k > 0; k--) {
      const uint32_t n = 1 + rnd(rnd(4) ? 16 : 128), s = rnd(rnd(3) ? 1200 : SECTORS - n);
      static uint8_t data[128 * 512];
      for (uint32_t i = 0; i < n * 128; i++) ((uint32_t *)data)[i] = rnd(0);
      if (du_before_write(du, s, n)) {   // (the card takes nothing: the image isn't written)
        must(fails != failed, "du_before_write");
        refused++;
        continue;
      }
      if (!du_point(du, DU_NEWEST) && !du_point(du, DU_SHUTDOWN)) full++;
      lseek(image_fd, s * 512, SEEK_SET);
      writing.sector = s;
      writing.n = n;
      t_write(image_fd, data, n * 512);
      writing.n = 0;
      memcpy(now + s * 512, data, n * 512);
      if (syncs && rnd(10) == 0) {
        du_syncing(du);
        t_fsync(image_fd);
        du_synced(du);
      }
    }
    // its end: Windows' shutdown, a session's end (a snapshot, or not), or neither
    du_syncing(du);
    t_fsync(image_fd);
    du_synced(du);
    const int end = rnd(5);
    if (end == 0) {
      shut_now();   // (from here on it may be that one)
      du_shut_down(du);
      if (du_point(du, DU_SHUTDOWN)) only_this_shutdown();
    } else if (end < 4) {
      const uint32_t id = next_id++;
      keep(id, now);
      du_snapshot(du, id);
      must(du_point(du, DU_NEWEST) == id || fails != failed, "du_snapshot");
    }
    for (int i = 0; i < DU_POINTS; i++) points[i] = du_point(du, i);
    t_close(image_fd);
    ended = -1;
    du_close(du);
    ended = 1;
    sure = fails == failed;
    if (!sure) ended = -1;
    cut = -1;
  }
  printf("undotest: seed %ld fine: %lu sessions, %lu writes, %lu power cuts (%lu in a write to the image), %lu errors of the card "
         "(%lu writes refused); %lu times others' changes, %lu without a record; back to the newest %lu, the older %lu, the "
         "shutdown %lu, %lu begun and finished later; %lu writes without a way back; %lu points compared, %lu times begun anew\n",
         seed, sessions, writes, cuts, torn, fails, refused, foreign, unkept, backs[0], backs[1], backs[2], finished, full, fits, anew);
  return 0;
}
