/* polyselect score's arguments (cado_murphy's names, src/driver/score_cmd.cpp), shared
 * with the pipeline's score steps, which build the reference driver's argument lists. */
#pragma once

#include <string>

#include "score/scorer.h"

namespace ps {

/* argv[0] is skipped; path receives the one non-option argument, if any. Returns false
 * with err set on a bad argument or value. -qpoints is split with strtok, so argv's
 * strings are changed. */
bool parse_score_args(int argc, char **argv, ScoreOptions &o, const char *&path, std::string &err);

} // namespace ps
