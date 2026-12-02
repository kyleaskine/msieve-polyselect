#pragma once

#include "driver/pipeline.h"
#include "driver/stage1_run.h"

namespace ps {

/* Resolve both halves together. A saved selection owns its settings across edits
 * to the defaults file, including a crash before stage 1 has opened its log. */
Json number_run_settings(const std::string &dir, const std::string &defaults, Stage1Args a,
                         PipelineSettings &s, const PipelineExec &x, const std::set<std::string> &given);
void print_number_settings(FILE *out, const std::string &dir, const Json &settings);

} // namespace ps
