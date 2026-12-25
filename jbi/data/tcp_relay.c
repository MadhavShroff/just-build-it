/* tcp-relay <host> <port>: copy stdin to a TCP socket and the socket to stdout.
 *
 * It replaces `busybox nc` inside a service container. That nc copies 1024 bytes at a time and leaves
 * Nagle on, so each message over 1 KB waited 41 ms for a delayed acknowledgement (2026-12-26).
 * After the end of stdin the socket stays open for the answer. It exits when the socket closes. */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>

static char buf[65536];

static ssize_t copy(int from, int to) {
    ssize_t n;
    do n = read(from, buf, sizeof buf); while (n < 0 && errno == EINTR);
    for (ssize_t done = 0; done < n;) {
        ssize_t w = write(to, buf + done, n - done);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return -1;
        done += w;
    }
    return n;
}

int main(int argc, char **argv) {
    struct sockaddr_in addr = {.sin_family = AF_INET};
    int one = 1, s;
    if (argc != 3 || inet_pton(AF_INET, argv[1], &addr.sin_addr) != 1) return 2;
    addr.sin_port = htons((unsigned short)atoi(argv[2]));
    signal(SIGPIPE, SIG_IGN);
    s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0 || connect(s, (struct sockaddr *)&addr, sizeof addr) < 0) return 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    struct pollfd fds[2] = {{.fd = 0, .events = POLLIN}, {.fd = s, .events = POLLIN}};
    for (;;) {
        if (poll(fds, 2, -1) < 0) {
            if (errno == EINTR) continue;
            return 1;
        }
        if (fds[1].revents && copy(s, 1) <= 0) return 0;
        if (fds[0].revents && copy(0, s) <= 0) {
            shutdown(s, SHUT_WR);
            fds[0].fd = -1;
        }
    }
}
