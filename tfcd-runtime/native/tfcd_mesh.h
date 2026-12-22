/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_MESH_H
#define TFCD_MESH_H
#include <stddef.h>
#include <stdint.h>

/* The caller owns all buffers. They are aligned, disjoint and contiguous.
   Four certified TfcdModel records, side^2 x 2 retained motors, count
   strictly increasing ids, count x 4 raw readings, count masks in W,E,N,S
   bit order, and five counters. Use the same policy, models, side, motors
   and storage over one lifetime. The first call must set reset (bit 1)
   with a complete frame. Bit 0 enables the reference whole-grid sweeps.
   After a failure discard storage and motors before continuing. */
size_t tfcd_mesh_bytes(uint32_t side);
int32_t tfcd_mesh_step(uint32_t side, const double *models, void *work, size_t bytes,
                       double *motors, uint32_t count, const uint32_t *ids,
                       const double *inputs, const uint8_t *links, uint32_t policy,
                       uint64_t *stats);
#endif
