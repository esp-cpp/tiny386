#ifndef DISKUNDO_H
#define DISKUNDO_H

#include <stddef.h>
#include <stdint.h>

/* A way back for a disk image (DISK_UNDO). Before a piece of it (32 KB) is written for the first time since the last
 * point, what it had goes into <image>.old. So the image is always the newest one, whole, and as fast to read as ever,
 * and it can be put back to a point: to where Windows was shut down last, or to the last two ends of a session, one of
 * which may have a snapshot of the machine, whose disk must be the one it was made with.
 *
 * It holds whenever the power goes: a piece is in the file, with its checksum, before the image is written; the points
 * are in a header with two places, written in turn; a way back that was begun is finished at the next du_open(). And
 * when the file can't be written: its points are gone then, for certain, before the image is written, or it isn't.
 *
 * An image that was changed by others (its size, its time, or its first 1 MB, with the file allocation table) has no
 * way back: its file begins anew. But not in the middle of a way back: the image may be half of each then, and the file
 * has the rest. There's no DiskUndo for it until the file is deleted. (Such an image is known by two pieces that have neither
 * what they had nor what they get, or by its first 1 MB: an older copy that differs in less is taken for the same.) */
typedef struct DiskUndo DiskUndo;

enum { DU_NEWEST, DU_OLDER, DU_SHUTDOWN, DU_POINTS };

/* sectors of the image, by whoever has it open: 0, else -1 */
typedef int DiskUndoRead(void *user, uint64_t sector, uint8_t *buf, int n);

/* The image's file, made if there's none. NULL: no memory, no such image, or no place for the file: du_forget() then.
 * random: any number that is another one each time (the same for all disks of a machine; a file that begins anew has the
 * image as it was found as its DU_SHUTDOWN, with the id random | 1). most: bytes the file may have: with more, there's no way back until
 * the next point; with more than half of them at a snapshot, it begins anew, and only that point stays */
DiskUndo *du_open(const char *image, uint32_t random, uint64_t most);
/* Before a session that keeps nothing: the image's file, if it has one, is worth nothing any more. 0; -1: it can't be
 * written; 1: the image is half way back, and needs the file. Both: no machine may run from the image */
int du_forget(const char *image);
/* How the last session ended: 1: with du_close(); 0: it was cut off, the image went on after the last point */
int du_was_closed(const DiskUndo *du);
/* The point's id (0: there's no such point), the pieces that go back for it */
uint32_t du_point(const DiskUndo *du, int point);
uint32_t du_pieces(const DiskUndo *du, int point);
/* Is the point there, and all its pieces (each one is read)? */
int du_can_go_back(DiskUndo *du, int point);
/* The image as it was at the point (nobody else may write to it): 0. Later points are gone then. -1: it can't, all is
 * as it was; but if du_half_way(), it was begun and is to be tried again (the next du_open() does): no machine may run
 * from the image */
int du_go_back(DiskUndo *du, int point);
int du_half_way(const DiskUndo *du);
/* The newest point's id, also while the header can't be written */
uint32_t du_file_id(const DiskUndo *du);
/* The number given to du_snapshot() with the point */
uint32_t du_tag(const DiskUndo *du, int point);
/* Up to DU_NOTES numbers (not 0) of the user's stay in the file, until it begins anew: is this one there? 0: it is now, or
 * isn't any more; -1: it can't be written, or there are too many */
#define DU_NOTES 8
int du_noted(const DiskUndo *du, uint32_t note);
int du_set_note(DiskUndo *du, uint32_t note, int on);

/* The session's reads of the image; then du_before_write() before each write to it: 0; -1: the image must not be written
 * (its file can't be, and would be wrong) */
void du_reader(DiskUndo *du, DiskUndoRead *read, void *user);
int du_before_write(DiskUndo *du, uint64_t sector, int n);

/* Before the image is synced or closed after writes, and after: its time changes, by us */
void du_syncing(DiskUndo *du);
void du_synced(DiskUndo *du);
/* In place of du_synced(), when it was only closed and opened again, in the middle of a session: its time alone is another */
void du_reopened(DiskUndo *du);
/* The points, with the image synced: Windows was shut down (the others go), a session's end (the newest one
 * becomes the older one). du_point() says if it is there: not if the card failed */
void du_shut_down(DiskUndo *du, uint32_t id);
void du_snapshot(DiskUndo *du, uint32_t id, uint32_t tag);
/* The session's end, with the image synced */
void du_close(DiskUndo *du);
/* or it was cut off: not all that was written is in the image */
void du_cut_off(DiskUndo *du);
/* there was none after all: du_was_closed() is the same next time */
void du_leave(DiskUndo *du);

#endif
