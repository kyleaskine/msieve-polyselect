/* The build's identity for run directories (defined in src/driver/main.cpp, which
 * includes the generated source_hash.h). */
#pragma once

namespace ps {

/* sha256 of the sources, Makefile and flags (`polyselect version`) */
const char *source_hash();

} // namespace ps
