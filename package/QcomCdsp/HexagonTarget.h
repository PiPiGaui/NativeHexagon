/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#pragma once

#include <stdint.h>

/* Attribute 6 is a firmware ID. It is neither the decimal skel arch nor
 * the ELF e_flags byte. Keep the transport choices tied to that ID. */
struct nh_target {
    uint32_t dsp_id;
    uint32_t arch;
    uint32_t elf_arch;
    uint32_t hvx_contexts;
    uint32_t sid_shift;
    uint32_t control64;
};

static inline const struct nh_target *nh_target_for_id(uint32_t id)
{
    static const struct nh_target sheng  = { 0x01008c73U, 73, 0x73, 4, 32, 0 };
    static const struct nh_target baldur = { 0x00008081U, 81, 0x81, 8, 56, 8 };
    if (id == sheng.dsp_id) return &sheng;
    if (id == baldur.dsp_id) return &baldur;
    return 0;
}

static inline uint64_t nh_dma_address(const struct nh_target *t, uint32_t cb, uint32_t iova)
{
    return ((uint64_t)cb << t->sid_shift) | iova;
}

static inline int nh_caps_match(const struct nh_target *t, const uint32_t caps[8])
{
    return t && caps[0] == 1 && caps[1] == t->arch && caps[2] == 128 &&
           caps[3] >= 1 && caps[3] <= t->hvx_contexts && caps[7] >= 64;
}
