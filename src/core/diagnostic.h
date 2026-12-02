#pragma once

#include <cstdarg>
#include <cstdio>
#include <termios.h>
#include <unistd.h>

namespace ps {

/* Redirected diagnostics are always writable. A background process can receive
 * SIGTTOU when it writes to its controlling terminal with TOSTOP enabled. */
inline bool can_write_stderr(bool is_terminal = isatty(STDERR_FILENO)) noexcept
{
    if (!is_terminal)
        return true;
    const pid_t foreground = tcgetpgrp(STDERR_FILENO);
    return foreground < 0 || foreground == getpgrp();
}

inline bool can_write_diagnostic() noexcept
{
    if (can_write_stderr())
        return true;
    termios settings{};
    return tcgetattr(STDERR_FILENO, &settings) == 0 && !(settings.c_lflag & TOSTOP);
}

inline void diagnostic(const char *format, ...) __attribute__((format(printf, 1, 2)));
inline void diagnostic(const char *format, ...)
{
    if (!can_write_diagnostic())
        return;
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
}

} // namespace ps
