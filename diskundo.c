/* A way back for a disk image: see diskundo.h */
#ifdef DISK_UNDO
#include "diskundo.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef DU_TEST
/* (rv32bench/undotest.c: the power goes in the middle of these; a file's time as FatFs has it) */
#include "undotest.h"
#endif

#define SECTOR 512
#define PIECE 64                               /* sectors */
#define PIECE_BYTES (PIECE * SECTOR)
#define RECORD_BYTES (SECTOR + PIECE_BYTES)    /* a record: its header, the piece */
#define HEADER_BYTES 4096                      /* the header, twice */
#define RECORDS_AT 32768
#define GROW (32 * RECORD_BYTES)               /* the file grows by that: its size is right on the card before it's used */

#define MAGIC 0x4f444e55                       /* "UNDO" */
#define RECORD_MAGIC 0x43455250
#define TABLE_MAGIC 0x4c424154                 /* "TABL": du_table() */
#define TABLE_SUMS (PIECE_BYTES / 4)
#define FORMAT 4
#define FIRST 32                               /* pieces looked at: 1 MB */

typedef struct {
	uint32_t id;           /* 0: none */
	uint32_t at;           /* records before it */
	uint32_t tag;          /* the user's */
} DuPoint;

typedef struct {
	uint32_t magic, format;
	uint32_t seq;          /* the newer header */
	uint32_t log;          /* this file's own number: in its records too (free clusters may hold another's) */
	uint32_t epoch;        /* records from count on count if they have it */
	uint32_t count;        /* records, when the header was written */
	int64_t size, mtime;   /* the image's */
	uint32_t open;         /* a session has the image */
	uint32_t unsure;       /* the image is being synced, */
	int64_t since;         /* since then: its time is mtime still, or a few seconds' at most after this */
	uint32_t going_back;   /* point + 1: begun, not finished */
	DuPoint points[DU_POINTS];
	uint32_t synced_at;    /* records when the image was synced last, */
	uint32_t first[FIRST]; /* and its first pieces' sums then */
	uint32_t notes[DU_NOTES];
	uint32_t sum;          /* of all before it */
} DuHeader;

typedef struct {
	uint32_t magic, log, epoch, index;
	uint32_t piece, data_sum;
	uint32_t sum;
} DuRecord;

struct DiskUndo {
	DuHeader h;
	int fd;
	char *image, *path;
	int64_t file_size;     /* of <image>.old */
	uint32_t pieces;
	uint8_t *kept;         /* a bit per piece: in the file since the last point */
	uint8_t *buf, *mem;    /* a record */
	int was_closed;
	int broken;            /* no way back any more: the header has no points */
	int lost;              /* the header on the card isn't h */
	uint32_t torn;         /* the piece + 1 that a way back was at when it was cut off (0: none) */
	int told;              /* it has a record of this session, since the last sync */
	uint64_t most;
	DiskUndoRead *read;
	void *user;
};

static uint32_t du_sum(const void *p, size_t size)
{
	const uint32_t *w = p;
	uint32_t h = 2166136261u;
	for (size_t i = 0; i < size / 4; i++) {
		h = (h ^ w[i]) * 0x9e3779b1u;
		h ^= h >> 15;
	}
	return h;
}

/* 0; -1: an error; 1: the file ends before (read) */
static int du_io(int fd, off_t pos, void *buf, size_t size, int wr)
{
	if (fd < 0 || lseek(fd, pos, SEEK_SET) != pos)
		return -1;
	for (uint8_t *p = buf; size;) {
		const ssize_t k = wr ? write(fd, p, size) : read(fd, p, size);
		if (k <= 0)
			return k == 0 && !wr ? 1 : -1;
		p += k;
		size -= k;
	}
	return 0;
}

/* there's no such file, for certain */
static int du_missing(const char *path)
{
	struct stat st;
	return stat(path, &st) != 0 && errno == ENOENT;
}

static off_t du_place(uint32_t index) { return RECORDS_AT + (off_t)index * RECORD_BYTES; }

/* (FatFs refuses a file that failed once, until it is opened again) */
static void du_reopen(DiskUndo *du)
{
	if (du->fd >= 0)
		close(du->fd);
	du->fd = open(du->path, O_RDWR);
}

static int du_put_header(DiskUndo *du)
{
	du->h.seq++;
	du->h.sum = du_sum(&du->h, offsetof(DuHeader, sum));
	memset(du->buf, 0, HEADER_BYTES);
	memcpy(du->buf, &du->h, sizeof(du->h));
	for (int again = 0; again < 2; again++) {
		if (again)
			du_reopen(du);
		if (!du_io(du->fd, (du->h.seq & 1) * HEADER_BYTES, du->buf, HEADER_BYTES, 1) && !fsync(du->fd)) {
			du->lost = 0;
			return 0;
		}
	}
	du->lost = 1;
	return -1;
}

/* 1: found; 0: there's none; -1: it can't be read */
static int du_get_header(DiskUndo *du)
{
	int found = 0;
	for (int i = 0; i < 2; i++) {
		DuHeader h;
		int r = du_io(du->fd, i * HEADER_BYTES, du->buf, HEADER_BYTES, 0);
		if (r < 0) {
			du_reopen(du);
			r = du_io(du->fd, i * HEADER_BYTES, du->buf, HEADER_BYTES, 0);
		}
		if (r < 0)
			return -1;
		if (r > 0)
			continue;
		memcpy(&h, du->buf, sizeof(h));
		if (h.magic != MAGIC || h.format != FORMAT || h.sum != du_sum(&h, offsetof(DuHeader, sum)))
			continue;
		if (!found || (int32_t)(h.seq - du->h.seq) > 0)
			du->h = h;
		found = 1;
	}
	return found;
}

/* record i into buf: 1 if it's one, and whole; 0: it isn't; -1: it can't be read */
static int du_get_record(DiskUndo *du, uint32_t i, DuRecord *r)
{
	if (du_place(i + 1) > du->file_size)
		return 0;
	int e = du_io(du->fd, du_place(i), du->buf, RECORD_BYTES, 0);
	if (e < 0) {
		du_reopen(du);
		e = du_io(du->fd, du_place(i), du->buf, RECORD_BYTES, 0);
	}
	if (e)
		return e < 0 ? -1 : 0;
	memcpy(r, du->buf, sizeof(*r));
	return r->magic == RECORD_MAGIC && r->log == du->h.log && r->index == i && r->piece < du->pieces &&
	       r->sum == du_sum(r, offsetof(DuRecord, sum)) && r->data_sum == du_sum(du->buf + SECTOR, PIECE_BYTES);
}

/* The records after the header was written (the session was cut off): 0; 1: one of them is damaged (there are more after
 * it, or none is there and the image was written), so what they were kept for is gone; -1: they can't be read */
static int du_find_records(DiskUndo *du, uint32_t *changed)
{
	DuRecord r;
	int k;
	*changed = 0;
	while ((k = du_get_record(du, du->h.count, &r)) > 0 && r.epoch == du->h.epoch)
		du->h.count++;
	/* (the last one may be a part of one: the image wasn't written then) */
	for (uint32_t i = 1; k >= 0 && i <= 64; i++)
		if ((k = du_get_record(du, du->h.count + i, &r)) > 0 && r.epoch == du->h.epoch)
			return 1;
	for (uint32_t i = du->h.synced_at; k >= 0 && i < du->h.count; i++)
		if ((k = du_get_record(du, i, &r)) > 0 && r.piece < FIRST)
			*changed |= 1u << r.piece;
		else if (k == 0)
			return 1;
	return k < 0 ? -1 : 0;
}

/* the image's first pieces: their sums into it (to), or compared with it, but for the skipped ones: 1: as they were */
static int du_first(DiskUndo *du, uint32_t *to, const uint32_t *with, uint32_t skip)
{
	int same = 1, fd = open(du->image, O_RDONLY);
	for (uint32_t p = 0; p < FIRST; p++) {
		const int64_t left = du->h.size - (int64_t)p * PIECE_BYTES;
		uint32_t sum = 0;
		if (left > 0 && !(skip >> p & 1)) {
			memset(du->buf, 0, PIECE_BYTES);
			sum = du_io(fd, (off_t)p * PIECE_BYTES, du->buf, left < PIECE_BYTES ? left : PIECE_BYTES, 0) ? 1 :
			      du_sum(du->buf, PIECE_BYTES) | 2;
			if (with && (sum == 1 || sum != with[p]))
				same = 0;
		}
		if (to)
			to[p] = sum;
	}
	if (fd >= 0)
		close(fd);
	return same;
}

/* a piece of the image into buf's data, 0 after its end: its sum; 0: it can't be read */
static uint32_t du_piece_sum(DiskUndo *du, int fd, uint32_t piece)
{
	const int64_t pos = (int64_t)piece * PIECE_BYTES, left = du->h.size - pos;
	memset(du->buf + SECTOR, 0, PIECE_BYTES);
	return du_io(fd, pos, du->buf + SECTOR, left < PIECE_BYTES ? left : PIECE_BYTES, 0) ? 0 :
	       du_sum(du->buf + SECTOR, PIECE_BYTES) | 1;
}

/* there's room for one record more: its new size is on the card before it's used: 0, else -1 */
static int du_grow(DiskUndo *du)
{
	if (du_place(du->h.count + 1) <= du->file_size)
		return 0;
	const int64_t size = du_place(du->h.count) + GROW;
	uint8_t none[SECTOR] = { 0 };
	if (du_io(du->fd, size - SECTOR, none, SECTOR, 1) || fsync(du->fd))
		return -1;
	du->file_size = size;
	return 0;
}

/* Before the image goes back to the records from at on: the sums of what these pieces are now, in their first records'
 * order, after the records. If the power goes then, each piece must be that, or what its record has: else it's another
 * image (a backup was put in its place, say). 0, else -1 */
static int du_table(DiskUndo *du, uint32_t at)
{
	uint32_t *sums = calloc(1, PIECE_BYTES), n = 0;
	const int fd = open(du->image, O_RDONLY);
	int bad = !sums || fd < 0;
	DuRecord r;
	memset(du->kept, 0, du->pieces / 8 + 1);
	for (uint32_t i = at; i < du->h.count && !bad; i++) {
		if (du_get_record(du, i, &r) <= 0 || n == TABLE_SUMS) {
			bad = 1;
		} else if (!(du->kept[r.piece / 8] >> (r.piece % 8) & 1)) {
			du->kept[r.piece / 8] |= 1 << (r.piece % 8);
			bad = !(sums[n++] = du_piece_sum(du, fd, r.piece));
		}
	}
	bad = bad || du_grow(du);
	if (!bad) {
		memset(du->buf, 0, SECTOR);
		memcpy(du->buf + SECTOR, sums, PIECE_BYTES);
		r = (DuRecord){ TABLE_MAGIC, du->h.log, du->h.epoch, du->h.count, 0, du_sum(du->buf + SECTOR, PIECE_BYTES), 0 };
		r.sum = du_sum(&r, offsetof(DuRecord, sum));
		memcpy(du->buf, &r, sizeof(r));
		bad = du_io(du->fd, du_place(du->h.count), du->buf, RECORD_BYTES, 1);
	}
	bad = bad || fsync(du->fd);
	if (fd >= 0)
		close(fd);
	free(sums);
	return bad ? -1 : 0;
}

/* A way back was begun, and cut off: is the image still the one it was begun with? 0: it is (changed: its first pieces that
 * have records); -1: it isn't, or that can't be told. (It may be another one, or this one, changed by others: then it is half
 * of each, and only the file has the rest) */
static int du_half_ours(DiskUndo *du, uint32_t *changed)
{
	const uint32_t at = du->h.points[du->h.going_back - 1].at;
	uint32_t *sums = malloc(PIECE_BYTES), n = 0, others = 0;
	const int fd = open(du->image, O_RDONLY);
	int bad = !sums || fd < 0;
	DuRecord r;
	*changed = 0;
	if (!bad) {
		bad = du_place(du->h.count + 1) > du->file_size || du_io(du->fd, du_place(du->h.count), du->buf, RECORD_BYTES, 0);
		memcpy(&r, du->buf, sizeof(r));
		bad = bad || r.magic != TABLE_MAGIC || r.log != du->h.log || r.index != du->h.count ||
		      r.sum != du_sum(&r, offsetof(DuRecord, sum)) || r.data_sum != du_sum(du->buf + SECTOR, PIECE_BYTES);
		if (!bad)
			memcpy(sums, du->buf + SECTOR, PIECE_BYTES);
	}
	memset(du->kept, 0, du->pieces / 8 + 1);
	for (uint32_t i = at; i < du->h.count && !bad; i++) {
		if (du_get_record(du, i, &r) <= 0 || n == TABLE_SUMS) {
			bad = 1;
		} else if (!(du->kept[r.piece / 8] >> (r.piece % 8) & 1)) {
			du->kept[r.piece / 8] |= 1 << (r.piece % 8);
			if (r.piece < FIRST)
				*changed |= 1u << r.piece;
			const uint32_t is = du_piece_sum(du, fd, r.piece);
			bad = !is;
			if (is != sums[n] && is != (r.data_sum | 1)) {
				others++;
				du->torn = r.piece + 1;
			}
			n++;
		}
	}
	if (fd >= 0)
		close(fd);
	free(sums);
	/* (the one that was being written may be a part of each) */
	return bad || others > 1 ? -1 : 0;
}

/* the image as it is now, synced: its time, its first pieces */
static void du_image_now(DiskUndo *du)
{
	struct stat st;
	if (stat(du->image, &st) == 0) {
		du->h.size = st.st_size;
		du->h.mtime = st.st_mtime;
	}
	du->h.synced_at = du->h.count;
	du_first(du, du->h.first, NULL, 0);
}

/* Before a sync of the image after writes: the power may go before its new time is in the header */
static int du_unsure(DiskUndo *du)
{
	du->h.unsure = 1;
	du->h.since = time(NULL);
	/* (FAT's years begin in 1980: a clock that was never set, in January 1970, is one in January 1980 there) */
	if (du->h.since < 365 * 86400)
		du->h.since += 315532800;
	return du_put_header(du);
}

/* the image's time is one we gave it */
static int du_ours(const DiskUndo *du, const struct stat *st)
{
	const int64_t t = st->st_mtime;
	return du->h.size == st->st_size &&
	       (t == du->h.mtime || (du->h.unsure && t >= du->h.since - 2 && t <= du->h.since + 10));
}

/* no records, no points */
static void du_empty(DiskUndo *du)
{
	du->h.count = 0;
	du->h.synced_at = 0;
	du->h.epoch++;
	du->h.going_back = 0;
	memset(du->h.points, 0, sizeof(du->h.points));
	memset(du->kept, 0, du->pieces / 8 + 1);
}

static void du_free(DiskUndo *du)
{
	if (du->fd >= 0)
		close(du->fd);
	free(du->image);
	free(du->path);
	free(du->kept);
	free(du->mem);
	free(du);
}

DiskUndo *du_open(const char *image, uint32_t random, uint64_t most)
{
	struct stat st;
	if (stat(image, &st) || st.st_size < PIECE_BYTES)
		return NULL;
	DiskUndo *du = calloc(1, sizeof(*du));
	if (!du)
		return NULL;
	du->fd = -1;
	du->most = most;
	du->pieces = (st.st_size + PIECE_BYTES - 1) / PIECE_BYTES;
	du->image = malloc(strlen(image) + 1);
	du->kept = calloc(1, du->pieces / 8 + 1);
	du->mem = malloc(RECORD_BYTES + 127);
	du->path = malloc(strlen(image) + 5);
	if (!du->image || !du->kept || !du->mem || !du->path) {
		du_free(du);
		return NULL;
	}
	strcpy(du->image, image);
	du->buf = (uint8_t *)(((uintptr_t)du->mem + 127) & ~(uintptr_t)127);
	sprintf(du->path, "%s.old", image);
	int is_new = du_missing(du->path);   /* (one that is there and can't be looked at or opened isn't made anew) */
	du->fd = open(du->path, is_new ? O_RDWR | O_CREAT | O_TRUNC : O_RDWR, 0666);
	du->file_size = du->fd < 0 ? 0 : lseek(du->fd, 0, SEEK_END);
	const int found = du->fd < 0 ? -1 : is_new ? 0 : du_get_header(du);
	if (found < 0) {
		du_free(du);
		return NULL;
	}
	if (!found) {
		memset(&du->h, 0, sizeof(du->h));
		du->h.magic = MAGIC;
		du->h.format = FORMAT;
		du->h.log = random;
		is_new = 1;
	}
	du->was_closed = !du->h.open;
	/* somebody else's changes: what the file has doesn't fit the image any more */
	int ours = !is_new && (du->h.going_back ? du->h.size == st.st_size : du_ours(du, &st));
	if (ours) {
		uint32_t changed;
		const int e = du->h.going_back ? du_half_ours(du, &changed) : du_find_records(du, &changed);
		if (e < 0) {
			du_free(du);
			return NULL;
		}
		ours = !e && du_first(du, NULL, du->h.first, changed);
	}
	du->h.size = st.st_size;
	du->h.mtime = st.st_mtime;
	du->h.unsure = 0;
	if (ours) {
		du->h.epoch++;
	} else {
		du_empty(du);
		du->was_closed = 1;
		du->h.points[DU_SHUTDOWN].id = random | 1;   /* (as it was found) */
		memset(du->h.notes, 0, sizeof(du->h.notes));
		du_image_now(du);
	}
	if (du->h.going_back && du_go_back(du, du->h.going_back - 1))
		return du;   /* (du_half_way()) */
	du->h.open = 1;
	if (du_put_header(du)) {
		if (is_new)
			unlink(du->path);
		du_free(du);
		return NULL;
	}
	return du;
}

int du_forget(const char *image)
{
	int result = -1;
	DiskUndo *du = calloc(1, sizeof(*du));
	if (!du)
		return -1;
	du->mem = malloc(HEADER_BYTES);
	du->buf = du->mem;
	du->path = malloc(strlen(image) + 5);
	du->fd = -1;
	if (du->mem && du->path) {
		sprintf(du->path, "%s.old", image);
		if (du_missing(du->path)) {
			result = 0;
		} else if ((du->fd = open(du->path, O_RDWR)) >= 0) {
			const int found = du_get_header(du);
			if (found <= 0) {
				result = found;   /* (it says nothing; or nobody knows what) */
			} else if (du->h.going_back) {
				result = 1;
			} else {
				memset(du->buf, 0, HEADER_BYTES);
				result = du_io(du->fd, 0, du->buf, HEADER_BYTES, 1) || du_io(du->fd, HEADER_BYTES, du->buf, HEADER_BYTES, 1) ||
				         fsync(du->fd) ? -1 : 0;
			}
		}
	}
	du_free(du);
	return result;
}

int du_was_closed(const DiskUndo *du) { return du->was_closed; }

int du_half_way(const DiskUndo *du) { return du->h.going_back != 0; }

uint32_t du_point(const DiskUndo *du, int point) { return du->broken || du->lost ? 0 : du->h.points[point].id; }

uint32_t du_file_id(const DiskUndo *du) { return du->h.points[DU_NEWEST].id; }

uint32_t du_tag(const DiskUndo *du, int point) { return du->h.points[point].tag; }

uint32_t du_pieces(const DiskUndo *du, int point) { return du->h.count - du->h.points[point].at; }

int du_noted(const DiskUndo *du, uint32_t note)
{
	for (int i = 0; i < DU_NOTES; i++)
		if (du->h.notes[i] == note)
			return 1;
	return 0;
}

int du_set_note(DiskUndo *du, uint32_t note, int on)
{
	if (du_noted(du, note) == (on != 0))
		return 0;
	for (int i = 0; i < DU_NOTES; i++)
		if (du->h.notes[i] == (on ? 0 : note)) {
			du->h.notes[i] = on ? note : 0;
			return du_put_header(du);
		}
	return -1;
}

int du_can_go_back(DiskUndo *du, int point)
{
	const DuPoint to = du->h.points[point];
	if (du->broken || !to.id || to.at > du->h.count)
		return 0;
	DuRecord r;
	for (uint32_t i = to.at; i < du->h.count; i++)
		if (du_get_record(du, i, &r) <= 0)
			return 0;
	return 1;
}

int du_go_back(DiskUndo *du, int point)
{
	const DuPoint to = du->h.points[point];
	DuRecord r;
	/* all pieces must be there, before anything is written */
	if (!du_can_go_back(du, point))
		return -1;
	if (to.at < du->h.count) {
		const int again = du->h.going_back != 0;   /* (du_open()'s: the sums are there) */
		int fd = open(du->image, O_RDWR);
		if (fd < 0 || (!again && du_table(du, to.at))) {
			if (fd >= 0)
				close(fd);
			return -1;
		}
		du->h.going_back = point + 1;
		if (du_put_header(du)) {
			close(fd);
			return -1;
		}
		/* (a piece may be there more than once: the first is the oldest. The one that was torn before all others: there's
		 * one at most then, whenever the power goes) */
		int bad = 0;
		for (int all = !du->torn; all < 2 && !bad; all++) {
			memset(du->kept, 0, du->pieces / 8 + 1);
			for (uint32_t i = to.at; i < du->h.count && !bad; i++) {
				if (du_get_record(du, i, &r) <= 0) {
					bad = 1;
				} else if ((all || r.piece + 1 == du->torn) && !(du->kept[r.piece / 8] >> (r.piece % 8) & 1)) {
					const int64_t pos = (int64_t)r.piece * PIECE_BYTES;
					const int64_t left = du->h.size - pos;
					bad = du_io(fd, pos, du->buf + SECTOR, left < PIECE_BYTES ? left : PIECE_BYTES, 1);
					du->kept[r.piece / 8] |= 1 << (r.piece % 8);
				}
			}
		}
		du->torn = 0;
		if (!bad)
			bad = du_unsure(du);
		if (fsync(fd))
			bad = 1;
		close(fd);
		if (bad)
			return -1;   /* (going_back: the next du_open() tries again) */
	}
	memset(du->kept, 0, du->pieces / 8 + 1);
	du->h.count = to.at;
	du_image_now(du);
	du->h.epoch++;
	du->h.going_back = 0;
	du->h.unsure = 0;
	/* the points after it */
	for (int i = 0; i < DU_POINTS; i++)
		if (i != point && du->h.points[i].id && (du->h.points[i].at > to.at || point == DU_SHUTDOWN || (point == DU_OLDER && i == DU_NEWEST)))
			du->h.points[i] = (DuPoint){ 0 };
	if (point == DU_OLDER) {
		du->h.points[DU_NEWEST] = to;
		du->h.points[DU_OLDER] = (DuPoint){ 0 };
	}
	if (du_put_header(du)) {
		du->h.going_back = point + 1;   /* (as the header on the card says) */
		return -1;
	}
	return 0;
}

void du_reader(DiskUndo *du, DiskUndoRead *read, void *user)
{
	du->read = read;
	du->user = user;
}

/* The file can't take a piece: no point is one any more, and it says so, before the image is written: 0 */
static int du_give_up(DiskUndo *du)
{
	du_empty(du);
	du->broken = 1;
	return du_put_header(du);
}

int du_before_write(DiskUndo *du, uint64_t sector, int n)
{
	if (du->broken)
		return du->lost ? du_give_up(du) : 0;
	for (uint32_t p = sector / PIECE, last = (sector + n - 1) / PIECE; p <= last && p < du->pieces; p++) {
		if (du->kept[p / 8] >> (p % 8) & 1)
			continue;
		const uint64_t from = (uint64_t)p * PIECE;
		const uint64_t left = du->h.size / SECTOR - from;
		const int k = left < PIECE ? left : PIECE;
		memset(du->buf, 0, SECTOR);
		if (k < PIECE)
			memset(du->buf + SECTOR + k * SECTOR, 0, (PIECE - k) * SECTOR);
		if (!du->read || du->read(du->user, from, du->buf + SECTOR, k))
			return du_give_up(du);
		DuRecord r = { RECORD_MAGIC, du->h.log, du->h.epoch, du->h.count, p, du_sum(du->buf + SECTOR, PIECE_BYTES), 0 };
		r.sum = du_sum(&r, offsetof(DuRecord, sum));
		if (du_place(du->h.count + 1) > du->most)
			return du_give_up(du);
		if (du_grow(du))
			return du_give_up(du);
		memcpy(du->buf, &r, sizeof(r));
		if (du_io(du->fd, du_place(du->h.count), du->buf, RECORD_BYTES, 1))
			return du_give_up(du);
		du->h.count++;
		du->kept[p / 8] |= 1 << (p % 8);
		/* the first one since the header: it says so, before the image is written (if that record can't be read later, the
		 * image still isn't at the point any more) */
		if (!du->told)
			du->told = !du_put_header(du);
	}
	return 0;
}

void du_shut_down(DiskUndo *du, uint32_t id)
{
	du_empty(du);
	du->h.points[DU_SHUTDOWN].id = id;
	du->broken = 0;
	du_put_header(du);
}

void du_snapshot(DiskUndo *du, uint32_t id, uint32_t tag)
{
	const int anew = du->broken || (uint64_t)du->h.count * RECORD_BYTES > du->most / 2;
	if (anew) {
		du_empty(du);
		du->broken = 0;
	}
	du->h.points[DU_OLDER] = du->h.points[DU_NEWEST];
	du->h.points[DU_NEWEST] = (DuPoint){ id, du->h.count, tag };
	du->told = 0;
	memset(du->kept, 0, du->pieces / 8 + 1);
	du_put_header(du);
}

void du_syncing(DiskUndo *du)
{
	du_unsure(du);
}

void du_synced(DiskUndo *du)
{
	du_image_now(du);   /* (for a point that begins anew as well) */
	du->h.unsure = 0;
	/* (what changes from here on has a record from synced_at on, also a piece that has one already) */
	memset(du->kept, 0, du->pieces / 8 + 1);
	du->told = 0;
	du_put_header(du);
}

void du_reopened(DiskUndo *du)
{
	struct stat st;
	if (stat(du->image, &st) == 0) {
		du->h.mtime = st.st_mtime;
		du->h.unsure = 0;
		du_put_header(du);
	}
}

static void du_end(DiskUndo *du, int is_open)
{
	if (!du->h.going_back) {
		du->h.open = is_open;
		du_put_header(du);
	}
	du_free(du);
}

void du_close(DiskUndo *du) { du_end(du, 0); }

void du_cut_off(DiskUndo *du) { du_end(du, 1); }

void du_leave(DiskUndo *du) { du_end(du, !du->was_closed); }
#endif
