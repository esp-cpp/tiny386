// undotest.c's files, for diskundo.c
int t_open(const char *path, int flags, ...);
int t_close(int fd);
ssize_t t_write(int fd, const void *buf, size_t size);
ssize_t t_read(int fd, void *buf, size_t size);
int t_fsync(int fd);
int t_stat(const char *path, struct stat *st);
time_t t_time(time_t *t);
#define open t_open
#define close t_close
#define write t_write
#define read t_read
#define fsync t_fsync
#define stat(p, s) t_stat(p, s)
#define time t_time
