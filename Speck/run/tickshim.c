/* tickshim: shorten the 10 ms sleep of samna's event-translation thread (the device layer created by open_device).
   Preloaded with LD_PRELOAD. Off by default; tickshim_set(ns) turns it on (0 turns it off). Only an exact 10 ms
   nanosleep() from a thread other than the main one is changed; every other sleep is passed through untouched. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
static _Atomic long fast_ns = 0;
static _Atomic long n_short = 0;
void tickshim_set(long ns) { fast_ns = ns; }
long tickshim_get(void) { return fast_ns; }
long tickshim_count(void) { return n_short; }
int nanosleep(const struct timespec *req, struct timespec *rem) {
    static int (*real)(const struct timespec *, struct timespec *) = 0;
    if (!real) real = (int (*)(const struct timespec *, struct timespec *))dlsym(RTLD_NEXT, "nanosleep");
    long f = fast_ns;
    if (f > 0 && req && req->tv_sec == 0 && req->tv_nsec == 10000000L && syscall(SYS_gettid) != getpid()) {
        struct timespec s = {0, f};
        n_short++;
        return real(&s, rem);
    }
    return real(req, rem);
}
