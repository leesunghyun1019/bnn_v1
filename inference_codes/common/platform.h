#ifndef PLATFORM_H
#define PLATFORM_H

#ifdef IBEX_PLATFORM
    /* ==================== RISC-V Ibex 용 ==================== */
    #include "simple_system_common.h"

#else
    /* ==================== x86 테스트용 ==================== */
    #include <stdio.h>
    #include <stdint.h>

    /* 성능 카운터: x86에서는 아무것도 안 함 */
    #define pcount_enable(x)

    /* 출력 함수 */
    static inline int puts_inline(const char *s) {
        printf("%s", s);
        return 0;
    }
    #define puts(x) puts_inline(x)

    static inline void puthex(uint32_t h) {
        printf("%08X", h);
    }

#endif

#endif  /* PLATFORM_H */