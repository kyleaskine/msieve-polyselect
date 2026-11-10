/* Logarithms used by the size-optimization objective (from msieve-s
 * stage23_gpu/include/sopt_math.h). matched_log::log is the host's own log on the
 * host and the glibc port selected by host_log_check.h on the device, so host and
 * device sopt see the same values. */
#pragma once
#include "sopt/mpint.h"
#include "core/host_log.h"

namespace ps { namespace dev {
PS_HD double sopt_log(double x)
{
    return matched_log::log(x);
}
} } // namespace ps::dev
