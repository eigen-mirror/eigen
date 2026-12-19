// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Below the rank-update kernel's scratch buffer size, so that the buffer is allocated on the heap.
#define EIGEN_STACK_ALLOCATION_LIMIT 1
#include "product_syrk_scratch.cpp"  // NOLINT(bugprone-suspicious-include): Compile the suite with a different configuration.
