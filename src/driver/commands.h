#pragma once

namespace ps {

/* polyselect score (src/driver/score_cmd.cpp) */
int cmd_score(int argc, char **argv);
/* polyselect sopt (src/driver/sopt_cmd.cpp) */
int cmd_sopt(int argc, char **argv);
/* polyselect ropt-search (src/driver/ropt_cmd.cpp) */
int cmd_ropt_search(int argc, char **argv);
/* polyselect import (src/driver/import_cmd.cpp) */
int cmd_import(int argc, char **argv);
/* polyselect ropt (src/driver/pipeline_cmd.cpp) */
int cmd_ropt(int argc, char **argv);
/* polyselect annotate (src/driver/pipeline_cmd.cpp) */
int cmd_annotate(int argc, char **argv);
/* polyselect stage1 (src/driver/stage1_cmd.cpp) */
int cmd_stage1(int argc, char **argv);
/* polyselect run (src/driver/run_cmd.cpp) */
int cmd_run(int argc, char **argv);
int cmd_number(int argc, char **argv);

} // namespace ps
