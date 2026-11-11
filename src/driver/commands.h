#pragma once

namespace ps {

/* polyselect score (src/driver/score_cmd.cpp) */
int cmd_score(int argc, char **argv);
/* polyselect sopt (src/driver/sopt_cmd.cpp) */
int cmd_sopt(int argc, char **argv);
/* polyselect ropt-search (src/driver/ropt_cmd.cpp) */
int cmd_ropt_search(int argc, char **argv);

} // namespace ps
