#include "driver/progress.h"
#include "core/diagnostic.h"

#include <sys/ioctl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace ps {

namespace {

bool supports_live_line()
{
    const char *term = std::getenv("TERM");
    return term && std::strcmp(term, "dumb") != 0;
}

} // namespace

RunProgress::RunProgress()
    : stderr_is_tty_(isatty(STDERR_FILENO)), live_terminal_(stderr_is_tty_ && supports_live_line())
{
}

RunProgress::~RunProgress()
{
    end_line();
}

bool RunProgress::can_write_stderr() const noexcept
{
    return ps::can_write_stderr(stderr_is_tty_);
}

bool RunProgress::interactive() const noexcept
{
    return live_terminal_ && can_write_stderr();
}

void RunProgress::update(Channel channel, const char *phase, bool force, const char *format, ...) noexcept
{
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!can_write_stderr()) {
            visible_ = false;
            return;
        }
        Line &line = lines_[channel];
        const auto now = std::chrono::steady_clock::now();
        const auto interval = std::chrono::milliseconds(live_terminal_ ? 500 : 15000);
        if (!force && line.phase == phase && now - line.last < interval)
            return;
        char text[256];
        va_list args;
        va_start(args, format);
        vsnprintf(text, sizeof text, format, args);
        va_end(args);
        line.phase = phase;
        line.text = text;
        line.last = now;
        if (live_terminal_) {
            render();
        } else {
            const std::time_t t = std::time(nullptr);
            std::tm local{};
            char stamp[32] = {};
            if (localtime_r(&t, &local))
                std::strftime(stamp, sizeof stamp, "%F %T", &local);
            fprintf(stderr, "[%s] %s: %s\n", stamp, phase, text);
            fflush(stderr);
        }
    } catch (...) {
        /* Progress is best effort, including when called by an OpenMP worker. */
    }
}

void RunProgress::erase() noexcept
{
    if (visible_ && can_write_stderr()) {
        fputs("\r\033[K", stderr);
        fflush(stderr);
    }
    visible_ = false;
}

void RunProgress::end_line() noexcept
{
    if (visible_ && can_write_stderr()) {
        fputc('\n', stderr);
        fflush(stderr);
    }
    visible_ = false;
}

void RunProgress::render() noexcept
{
    char text[768] = {};
    size_t used = 0;
    for (const Line &line : lines_) {
        if (line.phase.empty())
            continue;
        snprintf(text + used, sizeof text - used, "%s%s: %s", used ? " | " : "",
                 line.phase.c_str(), line.text.c_str());
        used += std::strlen(text + used);
    }
    erase();
    if (!used || !can_write_stderr())
        return;
    winsize size{};
    const size_t columns = ioctl(STDERR_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_col ? size.ws_col : 80;
    if (used >= columns) {
        const size_t limit = columns - 1;
        if (limit < 4) {
            std::memset(text, '.', limit);
            text[limit] = '\0';
        } else {
            size_t end = limit - 4;
            while (end && text[end] != ' ')
                --end;
            /* Truncate between words so a partial number can't look like a score. */
            if (end)
                std::memcpy(text + end, " ...", 5);
            else
                std::memcpy(text, "...", 4);
        }
    }
    fputs(text, stderr);
    fflush(stderr);
    visible_ = true;
}

void RunProgress::finish(Channel channel)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!lines_[channel].phase.empty())
        end_line();
    lines_[channel].phase.clear();
}

void RunProgress::message(FILE *out, const char *format, va_list args)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (out == stderr && !can_write_stderr()) {
        visible_ = false;
        return;
    }
    const bool redraw = visible_;
    erase();
    vfprintf(out, format, args);
    fflush(out);
    if (redraw)
        render();
}

} // namespace ps
