#ifndef NUMPY_CORE_SRC_COMMON_NPY_ATOMIC_HELPERS_H_
#define NUMPY_CORE_SRC_COMMON_NPY_ATOMIC_HELPERS_H_

#include <stdatomic.h>
#include <stddef.h>

/*
 * Store `value`, which must not be NULL, in the pointer slot `slot` if the
 * slot is still NULL. Returns NULL if this call stored it. Otherwise returns
 * the pointer already in the slot and the caller still owns `value`.
 *
 * `slot` is a `void *`, so its type is not checked. With C23 `typeof`, this
 * could become a macro that checks it.
 */
static inline void *
npy_publish_once(void *slot, void *value)
{
    void *expected = NULL;
    atomic_compare_exchange_strong_explicit(
            (_Atomic(void *) *)slot, &expected, value,
            memory_order_acq_rel, memory_order_acquire);
    return expected;
}

#define NPY_ATOMIC_LOAD_PTR_ACQUIRE(ptr)                                        \
        atomic_load_explicit((_Atomic(void *) *)&(ptr), memory_order_acquire)

#define NPY_ATOMIC_LOAD_PTR_RELAXED(ptr)                                        \
        atomic_load_explicit((_Atomic(void *) *)&(ptr), memory_order_relaxed)

#endif  /* NUMPY_CORE_SRC_COMMON_NPY_ATOMIC_HELPERS_H_ */
