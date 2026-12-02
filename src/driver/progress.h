/* Console progress for the integrated run. Workers can report concurrently. */
#pragma once

#include <array>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>

namespace ps {

class RunProgress {
  public:
    enum Channel { stage1, pipeline };

    RunProgress();
    ~RunProgress();
    bool interactive() const noexcept;

    /* The first update of a phase and forced updates bypass the time limit. */
    void update(Channel channel, const char *phase, bool force, const char *format, ...) noexcept
        __attribute__((format(printf, 5, 6)));
    void finish(Channel channel);
    /* Write a message without interrupting the progress line. */
    void message(FILE *out, const char *format, va_list args);

  private:
    struct Line {
        std::string phase, text;
        std::chrono::steady_clock::time_point last;
    };

    bool can_write_stderr() const noexcept;
    void render() noexcept;
    void erase() noexcept;
    void end_line() noexcept;

    const bool stderr_is_tty_;
    const bool live_terminal_;
    std::mutex mutex_;
    std::array<Line, 2> lines_;
    bool visible_ = false;
};

} // namespace ps
