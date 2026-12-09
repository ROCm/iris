# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Triton device-side RMA operations (load, store, copy, get, put, atomics).

These are the module-level functional API. For the OO API, see DeviceContext.
"""

import triton
import triton.language as tl
from iris.mem.triton.context import __translate
from iris.device import sdma_utils


@triton.jit
def load(
    pointer,
    to_rank,
    from_rank,
    heap_bases,
    mask=None,
    other=None,
    cache_modifier=None,
    volatile=False,
    hint: tl.constexpr = None,
):
    """
    Loads a value from the specified rank's memory location.

    This function performs a memory read operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and loading
    data from the target memory location. The load is **local** when
    ``to_rank == from_rank``, and **remote** (cross-GPU) otherwise.

    The ``cache_modifier`` is passed through to the underlying ``tl.load()``
    call. Cache modifiers control instruction-level cache behavior by setting
    the appropriate scope (``SC0``, ``SC1``) and non-temporal (``NT``) bits
    in the load instruction, following the CDNA ISA.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the pointer will be translated. Must be the current rank where the pointer is local.
        from_rank (int): The rank ID from which to read the data.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not load the data at address pointer[idx]. Defaults to None.
        other (Block, optional): Value to return for masked-out elements. If not provided, the result for masked-out elements is undefined. Defaults to None.
        cache_modifier (str, optional): Controls cache behavior of the load.

            Supported values:
                - None: *(default)* — Same as ".ca". Uses cache at all levels (CU, L2, LLC) with LRU policy.
                - ".ca": Cache at all levels (CU, L2, LLC) with LRU policy
                - ".cg": Bypasses the CU (L1) cache, streams through L2, and may hit in LLC but the line is not retained or inserted.
                - ".cv": Bypasses all GPU caches (CU and L2) and fetches directly from system memory. If data exists in the LLC, it may hit, but is not retained or inserted.
                        Ensures global coherence by invalidating stale GPU cache lines.

        volatile (bool, optional): If True, disables compiler optimizations that
            could reorder or eliminate the load.
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Use a scalar for 1-D (e.g. 16) or a tuple for N-D (e.g. (1, 16)). Defaults to None (no hint).

    Returns:
        Block: The loaded value from the target memory location.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Load data from rank 1's memory into the current rank
        >>>     cur_rank = 0      # Current rank
        >>>     remote_rank = 1   # Remote rank to load from
        >>>     data = iris.load(ptr, cur_rank, remote_rank, heap_bases)
        >>>     return data
    """
    translated_ptr = __translate(pointer, to_rank, from_rank, heap_bases, hint)
    result = tl.load(translated_ptr, mask=mask, other=other, cache_modifier=cache_modifier, volatile=volatile)
    return result


@triton.jit
def store(
    pointer,
    value,
    from_rank,
    to_rank,
    heap_bases,
    mask=None,
    hint: tl.constexpr = None,
    cache_modifier=None,
):
    """
    Writes data to the specified rank's memory location.

    This function performs a memory write operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and storing
    the provided data to the target memory location. The store is **local** when
    ``from_rank == to_rank``, and **remote** (cross-GPU) otherwise.

    The ``cache_modifier`` is passed through to the underlying ``tl.store()``
    call. Cache modifiers control instruction-level cache behavior by setting
    the appropriate scope (``SC0``, ``SC1``) and non-temporal (``NT``) bits
    in the store instruction, following the CDNA ISA.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        value (Block): The tensor of elements to be stored.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the data will be written.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not store the data at address pointer[idx]. Defaults to None.
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Use a scalar for 1-D (e.g. 16) or a tuple for N-D (e.g. (1, 16)). Defaults to None (no hint).
        cache_modifier (str, optional): Controls cache behavior of the store. Supported values are:

            - None: *(default)* — Same as ".wb". Uses write-back caching at all levels (CU, L2, LLC) with LRU policy.
            - ".wb": Write-back. Write-allocate on L1 miss, inserted into caches and written back later.
            - ".cg": Cache Global. Equivalent to ".wb" — stored through L1 → L2 → LLC under LRU.
            - ".cs": Cache Streaming. Bypasses L1, streamed through L2, not retained in LLC.
            - ".wt": Write-Through. Bypasses L1 and L2 (coherent cache bypass), may hit in LLC with LRU.

    Returns:
        None

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Store value 42 into rank 1's heap from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     value = 42
        >>>     iris.store(ptr, value, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    tl.store(translated_ptr, value, mask=mask, cache_modifier=cache_modifier)


@triton.jit
def copy(
    src_ptr,
    dst_ptr,
    from_rank,
    to_rank,
    cur_rank,
    heap_bases,
    mask=None,
    other=None,
    load_cache_modifier=None,
    store_cache_modifier=None,
    hint: tl.constexpr = None,
):
    """
    Copies data from the specified rank's memory into the destination rank's memory.
    This function performs the transfer by translating `src_ptr` from the `from_rank`'s address
    space to the `to_rank`'s address space, performing a masked load from the translated
    source, and storing the loaded data to `dst_ptr` in the `to_rank` memory location.
    It is undefined behaviour if neither `from_rank` nor `to_rank` is the `cur_rank`.

    The load is from ``from_rank`` (remote if ``from_rank != cur_rank``) and the store is to
    ``to_rank`` (remote if ``to_rank != cur_rank``).

    Args:
        src_ptr (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the `from_rank`'s local memory from which to read data.
        dst_ptr (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the `to_rank`'s local memory where the data will be written.
        from_rank (int): The rank ID that owns `src_ptr` (source rank).
        to_rank (int): The rank ID that will receive the data (destination rank).
        cur_rank (int): The rank ID issuing the copy operation. Must be either `from_rank` or `to_rank`.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not load from the translated src_ptr[idx] and do not store to dst_ptr[idx]. Defaults to None.
        other (Block, optional): Value to return for masked-out elements during the load operation. If not provided, the result for masked-out elements is undefined. Defaults to None.
        load_cache_modifier (str, optional): Controls cache behavior of the load. Supported values are:
            - None: *(default)* — Same as ".ca". Uses cache at all levels (CU, L2, LLC) with LRU policy.
            - ".ca": Cache at all levels (CU, L2, LLC) with LRU policy.
            - ".cg": Bypasses the CU (L1) cache, streams through L2, and may hit in LLC but the line is not retained or inserted.
            - ".cv": Bypasses all GPU caches (CU and L2) and fetches directly from system memory. If data exists in the LLC, it may hit, but is not retained or inserted.

        store_cache_modifier (str, optional): Controls cache behavior of the store. Supported values are:
            - None: *(default)* — Same as ".wb". Uses write-back caching at all levels (CU, L2, LLC) with LRU policy.
            - ".wb": Write-back. Write-allocate on L1 miss, inserted into caches and written back later.
            - ".cg": Cache Global. Equivalent to ".wb" — stored through L1 → L2 → LLC under LRU.
            - ".cs": Cache Streaming. Bypasses L1, streamed through L2, not retained in LLC.
            - ".wt": Write-Through. Bypasses L1 and L2 (coherent cache bypass), may hit in LLC with LRU.
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointers. Use a scalar for 1-D (e.g. 16) or a tuple for N-D (e.g. (1, 16)). Defaults to None (no hint).

    Returns:
        None

    Example:
        >>> @triton.jit
        >>> def kernel(remote_ptr, local_ptr, heap_bases):
        >>>     from_rank = 1
        >>>     to_rank = 0
        >>>     iris.copy(remote_ptr, local_ptr, from_rank, to_rank, to_rank, heap_bases)
    """

    cur_base = tl.load(heap_bases + cur_rank)

    from_base = tl.load(heap_bases + from_rank)
    to_base = tl.load(heap_bases + to_rank)

    src_ptr_int = tl.cast(src_ptr, tl.uint64)
    src_offset = src_ptr_int - cur_base

    dst_ptr_int = tl.cast(dst_ptr, tl.uint64)
    dst_offset = dst_ptr_int - cur_base

    from_base_byte = tl.cast(from_base, tl.pointer_type(tl.int8))
    to_base_byte = tl.cast(to_base, tl.pointer_type(tl.int8))

    translated_src = tl.cast(from_base_byte + src_offset, src_ptr.dtype)
    translated_dst = tl.cast(to_base_byte + dst_offset, dst_ptr.dtype)

    if hint is not None:
        translated_src = tl.max_contiguous(tl.multiple_of(translated_src, hint), hint)
        translated_dst = tl.max_contiguous(tl.multiple_of(translated_dst, hint), hint)

    data = tl.load(translated_src, mask=mask, other=other, cache_modifier=load_cache_modifier)
    tl.store(translated_dst, data, mask=mask, cache_modifier=store_cache_modifier)


@triton.jit
def get(
    from_ptr,
    to_ptr,
    from_rank,
    to_rank,
    heap_bases,
    mask=None,
    other=None,
    load_cache_modifier=None,
    store_cache_modifier=None,
    hint: tl.constexpr = None,
):
    """
    Copies data from the specified rank's memory to the current rank's local memory.

    This function performs a memory read operation by translating the `from_ptr`
    from the current rank's address space to the `from_rank`'s address space, loading data
    from the `from_rank`'s memory location, and storing it to the local `to_ptr`.

    The load is **remote** when ``from_rank != to_rank`` (reading from a peer GPU), while the
    store is **always local** (writing to `to_ptr` in the current rank's own memory).

    Args:
        from_ptr (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the current rank's address space that will be translated to the `from_rank`'s address space. Must be the current rank where the pointer is local.
        to_ptr (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the current rank's local memory where the data will be stored.
        from_rank (int): The `from_rank` ID from which to read the data.
        to_rank (int): The current rank ID where the data will be stored.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not load the data at address from_ptr[idx] and do not store to to_ptr[idx]. Defaults to None.
        other (Block, optional): Value to return for masked-out elements during the load operation. If not provided, the result for masked-out elements is undefined. Defaults to None.
        load_cache_modifier (str, optional): Controls cache behavior of the load (remote when ``from_rank != to_rank``). Supported values are:
            - None: *(default)* — Same as ".ca". Uses cache at all levels (CU, L2, LLC) with LRU policy.
            - ".ca": Cache at all levels (CU, L2, LLC) with LRU policy.
            - ".cg": Bypasses the CU (L1) cache, streams through L2, and may hit in LLC but the line is not retained or inserted.
            - ".cv": Bypasses all GPU caches (CU and L2) and fetches directly from system memory. If data exists in the LLC, it may hit, but is not retained or inserted.

        store_cache_modifier (str, optional): Controls cache behavior of the store. The store is always to local memory (``to_ptr``). Supported values are:
            - None: *(default)* — Same as ".wb". Uses write-back caching at all levels (CU, L2, LLC) with LRU policy.
            - ".wb": Write-back. Write-allocate on L1 miss, inserted into caches and written back later.
            - ".cg": Cache Global. Equivalent to ".wb" — stored through L1 → L2 → LLC under LRU.
            - ".cs": Cache Streaming. Bypasses L1, streamed through L2, not retained in LLC.
            - ".wt": Write-Through. Bypasses L1 and L2 (coherent cache bypass), may hit in LLC with LRU.
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Use a scalar for 1-D (e.g. 16) or a tuple for N-D (e.g. (1, 16)). Defaults to None (no hint).

    Returns:
        None

    Example:
        >>> @triton.jit
        >>> def kernel(remote_ptr, local_ptr, heap_bases):
        >>>     from_rank = 1
        >>>     to_rank = 0
        >>>     iris.get(remote_ptr, local_ptr, from_rank, to_rank, heap_bases)
    """
    translated_from_ptr = __translate(from_ptr, from_rank, to_rank, heap_bases, hint)

    data = tl.load(translated_from_ptr, mask=mask, other=other, cache_modifier=load_cache_modifier)

    tl.store(to_ptr, data, mask=mask, cache_modifier=store_cache_modifier)


@triton.jit
def put(
    from_ptr,
    to_ptr,
    from_rank,
    to_rank,
    heap_bases,
    mask=None,
    other=None,
    load_cache_modifier=None,
    store_cache_modifier=None,
    hint: tl.constexpr = None,
    copy_engine_ctx: tl.tensor = None,
    from_row_stride: tl.constexpr = 0,
    to_row_stride: tl.constexpr = 0,
    use_copy_engine: tl.constexpr = False,
    contiguous_copy: tl.constexpr = False,
    from_base_ptr=None,
    to_base_ptr=None,
):
    """
    Copies data from the current rank's local memory to the specified rank's memory.
    This function performs a memory write operation by loading data from the current
    rank's `from_ptr`, translating the `to_ptr` from the current rank's address
    space to the `to_rank`'s address space, and storing the data to the `to_rank` memory location.

    Supports both 1D (flat/linear) and 2D (tiled) copies:
    - 1D copies: Used for 1D pointer blocks, uses linear SDMA packets
    - 2D copies: Used for 2D pointer blocks, uses sub-window SDMA packets for better performance
    The load is **always local** (reading from the current rank's own ``from_ptr``), while the
    store is **remote** when ``from_rank != to_rank`` (writing to a peer GPU).

    Args:
        from_ptr (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the current rank's local memory from which to read data.
        to_ptr (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the current rank's address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        from_rank (int): The current rank ID from which to read the data.
        to_rank (int): The `to_rank` ID to which the data will be written.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        copy_engine_ctx (tl.tensor): Copy engine context for SDMA operations.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not load/copy data at that index.
            When ``use_copy_engine`` and ``contiguous_copy`` are true, ``mask=None`` copies the full pointer block.
            Defaults to None.
        other (Block, optional): Value to return for masked-out elements during the load operation. If not provided, the result for masked-out elements is undefined. Defaults to None.

        load_cache_modifier (str, optional): Controls cache behavior of the load (always local). Supported values are:
            - None: *(default)* — Same as ".ca". Uses cache at all levels (CU, L2, LLC) with LRU policy.
            - ".ca": Cache at all levels (CU, L2, LLC) with LRU policy.
            - ".cg": Bypasses the CU (L1) cache, streams through L2, and may hit in LLC but the line is not retained or inserted.
            - ".cv": Bypasses all GPU caches (CU and L2) and fetches directly from system memory. If data exists in the LLC, it may hit, but is not retained or inserted.

        store_cache_modifier (str, optional): Controls cache behavior of the store (remote when ``from_rank != to_rank``). Supported values are:
            - None: *(default)* — Same as ".wb". Uses write-back caching at all levels (CU, L2, LLC) with LRU policy.
            - ".wb": Write-back. Write-allocate on L1 miss, inserted into caches and written back later.
            - ".cg": Cache Global. Equivalent to ".wb" — stored through L1 → L2 → LLC under LRU.
            - ".cs": Cache Streaming. Bypasses L1, streamed through L2, not retained in LLC.
            - ".wt": Write-Through. Bypasses L1 and L2 (coherent cache bypass), may hit in LLC with LRU.
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Use a scalar for 1-D (e.g. 16) or a tuple for N-D (e.g. (1, 16)). Defaults to None (no hint).
        copy_engine_ctx (tl.tensor, optional): Copy engine context for SDMA operations. Required for SDMA bulk copies.
        from_row_stride (int, optional): Source row stride in elements for 2D SDMA copies. Defaults to 0.
        to_row_stride (int, optional): Destination row stride in elements for 2D SDMA copies. Defaults to 0.
        use_copy_engine (tl.constexpr, optional): Whether to use SDMA copy engine. Defaults to False (uses regular load/store).
        contiguous_copy (tl.constexpr, optional): Opt-in assertion that the masked pointer block represents one contiguous
            1D span or one rectangular 2D tile. SDMA bulk copies are only used when this is True; otherwise the function
            falls back to regular load/store semantics.
        from_base_ptr (triton.PointerType, optional): Base pointer of the source buffer. Required for 2D copies when use_copy_engine is True.
        to_base_ptr (triton.PointerType, optional): Base pointer of the destination buffer. Required for 2D copies when use_copy_engine is True.

    Returns:
        None

    Examples:
        1D (flat) copy:
        >>> @triton.jit
        >>> def kernel(local_ptr, remote_ptr, heap_bases, copy_engine_ctx):
        >>>     from_rank = 0
        >>>     to_rank = 1
        >>>     offsets = tl.arange(0, 256)
        >>>     iris.put(local_ptr + offsets, remote_ptr + offsets,
        >>>              from_rank, to_rank, heap_bases,
        >>>              mask=offsets < 256, copy_engine_ctx=copy_engine_ctx,
        >>>              use_copy_engine=True, contiguous_copy=True)

        2D (tiled) copy:
        >>> @triton.jit
        >>> def kernel(local_ptr, remote_ptr, heap_bases, copy_engine_ctx, base_ptr):
        >>>     from_rank = 0
        >>>     to_rank = 1
        >>>     iris.put(local_ptr, remote_ptr, from_rank, to_rank, heap_bases,
        >>>              to_row_stride=1024, from_row_stride=1024,
        >>>              mask=mask, copy_engine_ctx=copy_engine_ctx,
        >>>              use_copy_engine=True, contiguous_copy=True,
        >>>              from_base_ptr=base_ptr, to_base_ptr=base_ptr)
    """
    translated_to_ptr = __translate(to_ptr, from_rank, to_rank, heap_bases, hint)

    if not use_copy_engine or not contiguous_copy:
        data = tl.load(from_ptr, mask=mask, other=other, cache_modifier=load_cache_modifier)

        tl.store(translated_to_ptr, data, mask=mask, cache_modifier=store_cache_modifier)
    else:
        ctx = copy_engine_ctx + (sdma_utils.sdma_ep.QUEUE_DEVICE_CTX_SIZE * to_rank)
        queue_ptr_u32 = tl.load(ctx + 0).to(tl.pointer_type(tl.uint32))
        read_ptr = tl.load(ctx + 1).to(tl.pointer_type(tl.uint64))
        write_ptr = tl.load(ctx + 2).to(tl.pointer_type(tl.uint64))
        doorbell_ptr = tl.load(ctx + 3).to(tl.pointer_type(tl.uint64))
        cached_write_ptr = tl.load(ctx + 4).to(tl.pointer_type(tl.uint64))
        committed_write_ptr = tl.load(ctx + 5).to(tl.pointer_type(tl.uint64))

        dst_ptr_val = tl.min(translated_to_ptr.to(tl.uint64))
        # Extract source address (min of pointer block where data is stored)
        src_ptr_u64 = from_ptr.to(tl.uint64)
        src_ptr_val = tl.min(src_ptr_u64)

        # Element size in bytes from the pointee dtype (handles fp8, fp16, fp32, int*, ...)
        element_size_bytes = from_ptr.dtype.element_ty.primitive_bitwidth // 8
        tl.static_assert(
            from_ptr.dtype.element_ty.primitive_bitwidth >= 8,
            "iris.put with the copy engine does not support sub-byte element types (e.g. bool / int1)",
        )

        is_2d_copy: tl.constexpr = len(from_ptr.shape) == 2

        # Early return for zero-size transfers (no-op): the copy packets' size fields are 1-based
        if mask is not None:
            if tl.sum(mask.to(tl.int32)) == 0:
                return

        # Determine packet size based on copy type
        # Linear copy packet: 32 bytes for 1D, Sub-window copy packet: 80 bytes for 2D
        command_in_bytes = (
            sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
            if is_2d_copy
            else sdma_utils.sdma_ep.COPY_LINEAR_COMMAND_BYTES
        )

        # Acquire space in the queue
        base, offset = sdma_utils.acquire_fadd(
            queue_ptr_u32,
            read_ptr,
            write_ptr,
            doorbell_ptr,
            cached_write_ptr,
            committed_write_ptr,
            command_in_bytes,
        )

        # Write padding NOPs if we wrapped around
        sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)

        # Place the appropriate packet type
        packet_offset_bytes = base + offset

        if not is_2d_copy:
            if mask is None:
                size_bytes = tl.full((), from_ptr.numel * element_size_bytes, dtype=tl.uint32)
            else:
                # For 1D copies, mask is 1D, so just sum all elements
                mask_int = mask.to(tl.int32)
                num_elements = tl.sum(mask_int, axis=0)
                size_bytes = (num_elements * element_size_bytes).to(tl.uint32)

            # Place linear copy packet for 1D/flat copies
            sdma_utils.place_copy_packet(
                queue_ptr_u32,
                packet_offset_bytes,
                size_bytes,
                src_ptr_val,
                dst_ptr_val,
            )
        else:
            if mask is None:
                num_elements_per_stride = tl.full((), from_ptr.shape[1], dtype=tl.uint32)
                num_strides = tl.full((), from_ptr.shape[0], dtype=tl.uint32)
            else:
                # For 2D copies, mask is 2D [M, N], use axis operations
                mask_int = mask.to(tl.int32)
                num_elements_per_stride = tl.max(tl.sum(mask_int, axis=-1))
                num_strides = tl.max(tl.sum(mask_int, axis=0))
            size_bytes = (num_elements_per_stride * element_size_bytes).to(tl.uint32)
            src_stride = (from_row_stride * element_size_bytes).to(tl.uint32)
            dst_stride = (to_row_stride * element_size_bytes).to(tl.uint32)

            # Place sub-window copy packet for 2D tiled copies
            # Calculate base addresses and offsets for sub-window copy
            src_base = from_base_ptr.to(tl.uint64)
            dst_base = __translate(to_base_ptr, from_rank, to_rank, heap_bases).to(tl.uint64)

            # Calculate tile offset from base
            tile_offset_bytes = src_ptr_val - src_base
            src_y_val = (tile_offset_bytes // src_stride).to(tl.uint32)
            src_x_val = (tile_offset_bytes % src_stride).to(tl.uint32)

            tile_offset_bytes_dst = dst_ptr_val - dst_base
            dst_y_val = (tile_offset_bytes_dst // dst_stride).to(tl.uint32)
            dst_x_val = (tile_offset_bytes_dst % dst_stride).to(tl.uint32)

            sdma_utils.place_sub_window_copy_packet(
                queue_ptr_u32,
                packet_offset_bytes,
                src_base,
                dst_base,
                tile_width=size_bytes,
                tile_height=num_strides,
                src_buffer_pitch=src_stride,
                dst_buffer_pitch=dst_stride,
                src_x=src_x_val,
                src_y=src_y_val,
                dst_x=dst_x_val,
                dst_y=dst_y_val,
            )

        # Submit the command to the queue
        pending_wptr = base + offset + command_in_bytes
        sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr)


@triton.jit
def atomic_add(
    pointer,
    val,
    from_rank,
    to_rank,
    heap_bases,
    mask=None,
    sem=None,
    scope=None,
    hint: tl.constexpr = None,
    copy_engine_ctx=None,
    use_copy_engine: tl.constexpr = False,
):
    """
    Performs an atomic add at the specified rank's memory location.

    This function performs an atomic addition operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    adding the provided data to the `to_rank` memory location. If the `from_rank` and `to_rank` are the same,
    this function performs a local atomic addition operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): The memory locations in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        val (Block of dtype=pointer.dtype.element_ty): The values with which to perform the atomic operation.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not perform the atomic operation at address pointer[idx]. Defaults to None.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". If not provided, the function defaults to using "acq_rel" semantics.
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). The default value is "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).
        copy_engine_ctx (tl.tensor, optional): Copy engine context used when issuing SDMA-backed atomics. Required when ``use_copy_engine`` is True.
        use_copy_engine (tl.constexpr, optional): Whether to route the atomic through the SDMA copy engine. Defaults to False.

    Returns:
        Block: The data stored at pointer before the atomic operation.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Atomically add 5 to rank 1's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     increment = 5
        >>>     old_val = iris.atomic_add(ptr, increment, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    if not use_copy_engine:
        return tl.atomic_add(translated_ptr, val, mask=mask, sem=sem, scope=scope)
    else:
        handle = copy_engine_ctx + (sdma_utils.sdma_ep.QUEUE_DEVICE_CTX_SIZE * to_rank)
        queue_ptr_u32 = tl.load(handle + 0).to(tl.pointer_type(tl.uint32))
        read_ptr = tl.load(handle + 1).to(tl.pointer_type(tl.uint64))
        write_ptr = tl.load(handle + 2).to(tl.pointer_type(tl.uint64))
        doorbell_ptr = tl.load(handle + 3).to(tl.pointer_type(tl.uint64))
        cached_write_ptr = tl.load(handle + 4).to(tl.pointer_type(tl.uint64))
        committed_write_ptr = tl.load(handle + 5).to(tl.pointer_type(tl.uint64))

        dst_ptr_val = translated_ptr.to(tl.uint64)

        command_in_bytes = sdma_utils.sdma_ep.ATOMIC_COMMAND_BYTES
        # Acquire space (returns base index and wraparound offset)
        base, offset = sdma_utils.acquire_fadd(
            # base = sdma_utils.acquire(
            queue_ptr_u32,
            read_ptr,
            write_ptr,
            doorbell_ptr,
            cached_write_ptr,
            committed_write_ptr,
            command_in_bytes,
        )
        # Write padding NOPs if we wrapped around
        sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)

        # Calculate packet position (base + offset for wraparound)
        packet_offset_bytes = base + offset

        # Place command packet
        is_64_bit: tl.constexpr = pointer.dtype.element_ty.primitive_bitwidth == 64
        sdma_utils.place_atomic_add_packet(queue_ptr_u32, packet_offset_bytes, dst_ptr_val, val, is_64_bit)

        # Submit command
        pending_wptr = base + offset + command_in_bytes
        sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr)


@triton.jit
def atomic_sub(
    pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None, hint: tl.constexpr = None
):
    """
    Atomically subtracts data from the specified rank's memory location.

    This function performs an atomic subtraction operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    subtracting the provided data from the `to_rank` memory location. If the `from_rank` and `to_rank` are the same,
    this function performs a local atomic subtraction operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        val (Block): The tensor of elements to be subtracted atomically.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not perform the atomic operation at address pointer[idx]. Defaults to None.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". Defaults to "acq_rel".
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). Defaults to "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).

    Returns:
        Block: The value at the memory location before the atomic subtraction.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Atomically subtract 3 from rank 2's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 2   # Remote rank (destination)
        >>>     decrement = 3
        >>>     old_val = iris.atomic_sub(ptr, decrement, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    return tl.atomic_sub(translated_ptr, val, mask=mask, sem=sem, scope=scope)


@triton.jit
def atomic_cas(
    pointer,
    cmp,
    val,
    from_rank,
    to_rank,
    heap_bases,
    sem=None,
    scope=None,
    hint: tl.constexpr = None,
    copy_engine_ctx=None,
    use_copy_engine: tl.constexpr = False,
):
    """
    Atomically compares and exchanges the specified rank's memory location.

    This function performs an atomic compare-and-swap operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    comparing the current value with the expected value, then writing the new value if they match.
    If the `from_rank` and `to_rank` are the same, this function performs a local atomic compare-and-swap operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): Pointer in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        cmp (Block): The expected value to be compared with the current value at the memory location.
        val (Block): The new value to be written if the compare succeeds.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". Defaults to "acq_rel".
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). Defaults to "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).
        copy_engine_ctx (tl.tensor, optional): Copy engine context used when issuing SDMA-backed atomics. Required when ``use_copy_engine`` is True.
        use_copy_engine (tl.constexpr, optional): Whether to route the CAS through the SDMA copy engine. Defaults to False.

    Returns:
        Block: The value contained at the memory location before the atomic operation attempt.

    Note:
        The SDMA implementation used when ``use_copy_engine`` is True does not
        provide the previous value stored at ``pointer``. In that case this
        function returns the compare operand ``cmp``.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Compare-and-swap on rank 1's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     expected = 0
        >>>     new_val = 42
        >>>     old_val = iris.atomic_cas(ptr, expected, new_val, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    if not use_copy_engine:
        return tl.atomic_cas(translated_ptr, cmp, val, sem=sem, scope=scope)
    else:
        handle = copy_engine_ctx + (sdma_utils.sdma_ep.QUEUE_DEVICE_CTX_SIZE * to_rank)
        queue_ptr_u32 = tl.load(handle + 0).to(tl.pointer_type(tl.uint32))
        read_ptr = tl.load(handle + 1).to(tl.pointer_type(tl.uint64))
        write_ptr = tl.load(handle + 2).to(tl.pointer_type(tl.uint64))
        doorbell_ptr = tl.load(handle + 3).to(tl.pointer_type(tl.uint64))
        cached_write_ptr = tl.load(handle + 4).to(tl.pointer_type(tl.uint64))
        committed_write_ptr = tl.load(handle + 5).to(tl.pointer_type(tl.uint64))

        dst_ptr_val = translated_ptr.to(tl.uint64)

        command_in_bytes = sdma_utils.sdma_ep.ATOMIC_COMMAND_BYTES
        # Acquire space (returns base index and wraparound offset)
        base, offset = sdma_utils.acquire_fadd(
            queue_ptr_u32,
            read_ptr,
            write_ptr,
            doorbell_ptr,
            cached_write_ptr,
            committed_write_ptr,
            command_in_bytes,
        )
        # Write padding NOPs if we wrapped around
        sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)

        # Calculate packet position (base + offset for wraparound)
        packet_offset_bytes = base + offset

        # Place command packet
        sdma_utils.place_atomic_cas_packet(queue_ptr_u32, packet_offset_bytes, dst_ptr_val, cmp, val)

        # Submit command
        pending_wptr = base + offset + command_in_bytes
        sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr)

        return cmp


@triton.jit
def atomic_xchg(
    pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None, hint: tl.constexpr = None
):
    """
    Performs an atomic exchange at the specified rank's memory location.

    This function performs an atomic exchange operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    exchanging the current value with the provided new value. If the `from_rank` and `to_rank` are the same,
    this function performs a local atomic exchange operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): The memory locations in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        val (Block of dtype=pointer.dtype.element_ty): The values with which to perform the atomic operation.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not perform the atomic operation at address pointer[idx]. Defaults to None.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". If not provided, the function defaults to using "acq_rel" semantics.
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). The default value is "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).

    Returns:
        Block: The data stored at pointer before the atomic operation.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Exchange value with rank 1's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     new_value = 99
        >>>     old_val = iris.atomic_xchg(ptr, new_value, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    return tl.atomic_xchg(translated_ptr, val, mask=mask, sem=sem, scope=scope)


@triton.jit
def atomic_xor(
    pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None, hint: tl.constexpr = None
):
    """
    Performs an atomic xor at the specified rank's memory location.

    This function performs an atomic xor operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    xoring the provided data to the `to_rank` memory location. If the `from_rank` and `to_rank` are the same,
    this function performs a local atomic xor operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): The memory locations in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        val (Block of dtype=pointer.dtype.element_ty): The values with which to perform the atomic operation.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not perform the atomic operation at address pointer[idx]. Defaults to None.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". If not provided, the function defaults to using "acq_rel" semantics.
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). The default value is "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).

    Returns:
        Block: The data stored at pointer before the atomic operation.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Atomically XOR with rank 1's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     mask_val = 0xFF
        >>>     old_val = iris.atomic_xor(ptr, mask_val, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    return tl.atomic_xor(translated_ptr, val, mask=mask, sem=sem, scope=scope)


@triton.jit
def atomic_and(
    pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None, hint: tl.constexpr = None
):
    """
    Performs an atomic and at the specified rank's memory location.

    This function performs an atomic and operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    anding the provided data to the `to_rank` memory location. If the `from_rank` and `to_rank` are the same,
    this function performs a local atomic and operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): The memory locations in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        val (Block of dtype=pointer.dtype.element_ty): The values with which to perform the atomic operation.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not perform the atomic operation at address pointer[idx]. Defaults to None.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". If not provided, the function defaults to using "acq_rel" semantics.
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). The default value is "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).

    Returns:
        Block: The data stored at pointer before the atomic operation.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Atomically AND with rank 1's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     mask_val = 0x0F
        >>>     old_val = iris.atomic_and(ptr, mask_val, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    return tl.atomic_and(translated_ptr, val, mask=mask, sem=sem, scope=scope)


@triton.jit
def atomic_or(pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None, hint: tl.constexpr = None):
    """
    Performs an atomic or at the specified rank's memory location.

    This function performs an atomic or operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    oring the provided data to the `to_rank` memory location. If the `from_rank` and `to_rank` are the same,
    this function performs a local atomic or operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): The memory locations in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        val (Block of dtype=pointer.dtype.element_ty): The values with which to perform the atomic operation.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not perform the atomic operation at address pointer[idx]. Defaults to None.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". If not provided, the function defaults to using "acq_rel" semantics.
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). The default value is "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).

    Returns:
        Block: The data stored at pointer before the atomic operation.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Atomically OR with rank 1's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     mask_val = 0xF0
        >>>     old_val = iris.atomic_or(ptr, mask_val, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    return tl.atomic_or(translated_ptr, val, mask=mask, sem=sem, scope=scope)


@triton.jit
def atomic_min(
    pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None, hint: tl.constexpr = None
):
    """
    Performs an atomic min at the specified rank's memory location.

    This function performs an atomic min operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    performing the min on the provided data to the `to_rank` memory location. If the `from_rank` and `to_rank` are the same,
    this function performs a local atomic min operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): The memory locations in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        val (Block of dtype=pointer.dtype.element_ty): The values with which to perform the atomic operation.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not perform the atomic operation at address pointer[idx]. Defaults to None.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". If not provided, the function defaults to using "acq_rel" semantics.
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). The default value is "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).

    Returns:
        Block: The data stored at pointer before the atomic operation.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Atomically find minimum with rank 1's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     new_val = 10
        >>>     old_val = iris.atomic_min(ptr, new_val, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    return tl.atomic_min(translated_ptr, val, mask=mask, sem=sem, scope=scope)


@triton.jit
def atomic_max(
    pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None, hint: tl.constexpr = None
):
    """
    Performs an atomic max at the specified rank's memory location.

    This function performs an atomic max operation by translating the pointer
    from the `from_rank`'s address space to the `to_rank`'s address space and atomically
    performing the max on the provided data to the `to_rank` memory location. If the `from_rank` and `to_rank` are the same,
    this function performs a local atomic max operation.

    Args:
        pointer (triton.PointerType, or block of dtype=triton.PointerType): The memory locations in the `from_rank`'s address space that will be translated to the `to_rank`'s address space. Must be the current rank where the pointer is local.
        val (Block of dtype=pointer.dtype.element_ty): The values with which to perform the atomic operation.
        from_rank (int): The rank ID from which the pointer originates. Must be the current rank where the pointer is local.
        to_rank (int): The rank ID to which the atomic operation will be performed.
        heap_bases (triton.PointerType): Array containing the heap base addresses for all ranks.
        mask (Block of triton.int1, optional): If mask[idx] is false, do not perform the atomic operation at address pointer[idx]. Defaults to None.
        sem (str, optional): Specifies the memory semantics for the operation. Acceptable values are "acquire", "release", "acq_rel" (stands for "ACQUIRE_RELEASE"), and "relaxed". If not provided, the function defaults to using "acq_rel" semantics.
        scope (str, optional): Defines the scope of threads that observe the synchronizing effect of the atomic operation. Acceptable values are "gpu" (default), "cta" (cooperative thread array, thread block), or "sys" (stands for "SYSTEM"). The default value is "gpu".
        hint (int or tuple, optional): Vectorization hint passed to tl.multiple_of / tl.max_contiguous on the translated pointer. Defaults to None (no hint).

    Returns:
        Block: The data stored at pointer before the atomic operation.

    Example:
        >>> @triton.jit
        >>> def kernel(ptr, heap_bases):
        >>>     # Atomically find maximum with rank 1's memory from rank 0
        >>>     cur_rank = 0      # Current rank (source)
        >>>     remote_rank = 1   # Remote rank (destination)
        >>>     new_val = 100
        >>>     old_val = iris.atomic_max(ptr, new_val, cur_rank, remote_rank, heap_bases)
    """
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases, hint)
    return tl.atomic_max(translated_ptr, val, mask=mask, sem=sem, scope=scope)


@triton.jit
def put_rects(
    from_base_ptr,
    to_base_ptr,
    from_rank,
    to_rank,
    heap_bases,
    copy_engine_ctx: tl.tensor,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    transfer_start,
    transfer_count,
    stride_n_bytes,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    MAX_RECTS: tl.constexpr,
    hint: tl.constexpr = None,
):
    """
    Enqueue ``transfer_count`` 2D SUB_WINDOW_COPY packets in one SDMA submission (one doorbell).

    The no-wait counterpart of wait_then_put_tile_batch(), for producers that submit only once the
    data is ready (e.g. from a GEMM epilogue). Rectangles are described by the same metadata arrays.

    Args:
        from_base_ptr: Source base pointer (scalar) in current rank's local memory
        to_base_ptr: Destination base pointer (scalar) - translated to to_rank's address space
        from_rank: Current rank ID
        to_rank: Remote rank ID to write to
        heap_bases: Array of heap base addresses for all ranks
        copy_engine_ctx: Copy engine context for SDMA operations
        transfer_row_offsets, transfer_col_offsets, transfer_width_bytes, transfer_heights: Per-rectangle
            metadata, indexed by transfer_start + i
        transfer_start: Index of the first rectangle in the metadata arrays
        transfer_count: Number of rectangles to enqueue (must be <= MAX_RECTS)
        stride_n_bytes: Byte stride of one column step in the source/destination buffers
        src_pitch: Source row stride in bytes
        dst_pitch: Destination row stride in bytes
        MAX_RECTS: Compile-time upper bound on transfer_count (loop trip count)
        hint: Vectorization hint for translated pointers
    """
    translated_to_base_ptr = __translate(to_base_ptr, from_rank, to_rank, heap_bases, hint)
    queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr = _load_queue_ctx(
        copy_engine_ctx, to_rank
    )
    copy_packet_bytes = sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    command_in_bytes = transfer_count * copy_packet_bytes
    base, offset = sdma_utils.acquire_fadd(
        queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr, command_in_bytes
    )
    sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)
    _place_tile_copies(
        queue_ptr_u32,
        base + offset,
        from_base_ptr.to(tl.uint64),
        translated_to_base_ptr.to(tl.uint64),
        transfer_row_offsets,
        transfer_col_offsets,
        transfer_width_bytes,
        transfer_heights,
        transfer_start,
        transfer_count,
        stride_n_bytes,
        src_pitch,
        dst_pitch,
        MAX_RECTS,
    )
    sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, base + offset + command_in_bytes)


@triton.jit
def put_signal_rects(
    from_base_ptr,
    to_base_ptr,
    from_rank,
    to_rank,
    heap_bases,
    copy_engine_ctx: tl.tensor,
    signal_flag_ptr,
    signal_value,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    transfer_start,
    transfer_count,
    stride_n_bytes,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    MAX_RECTS: tl.constexpr,
    hint: tl.constexpr = None,
):
    """
    put_rects() plus one ATOMIC add of ``signal_value`` to ``signal_flag_ptr``'s counterpart on
    ``to_rank``, in the same submission: the in-order queue raises the flag after every rectangle.
    The ATOMIC is 64-bit for an int64 flag, 32-bit otherwise.
    """
    translated_to_base_ptr = __translate(to_base_ptr, from_rank, to_rank, heap_bases, hint)
    translated_signal_ptr = __translate(signal_flag_ptr, from_rank, to_rank, heap_bases, hint)
    queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr = _load_queue_ctx(
        copy_engine_ctx, to_rank
    )
    copy_packet_bytes = sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    atomic_packet_bytes = sdma_utils.sdma_ep.ATOMIC_COMMAND_BYTES
    command_in_bytes = transfer_count * copy_packet_bytes + atomic_packet_bytes
    base, offset = sdma_utils.acquire_fadd(
        queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr, command_in_bytes
    )
    sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)
    packet_offset_bytes = base + offset
    _place_tile_copies(
        queue_ptr_u32,
        packet_offset_bytes,
        from_base_ptr.to(tl.uint64),
        translated_to_base_ptr.to(tl.uint64),
        transfer_row_offsets,
        transfer_col_offsets,
        transfer_width_bytes,
        transfer_heights,
        transfer_start,
        transfer_count,
        stride_n_bytes,
        src_pitch,
        dst_pitch,
        MAX_RECTS,
    )
    sdma_utils.place_atomic_add_packet(
        queue_ptr_u32,
        packet_offset_bytes + transfer_count * copy_packet_bytes,
        translated_signal_ptr.to(tl.uint64),
        signal_value,
        translated_signal_ptr.dtype.element_ty.primitive_bitwidth == 64,  # ATOMIC width follows the flag's dtype
    )
    sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, packet_offset_bytes + command_in_bytes)


@triton.jit
def quiet(copy_engine_ctx: tl.tensor, to_rank):
    """
    Wait for all submitted SDMA operations to complete for the specified destination rank.

    Polls the hardware read pointer until it catches up to the committed write pointer,
    ensuring all previously submitted SDMA packets to the destination rank have been processed.

    Args:
        copy_engine_ctx: Copy engine context tensor containing queue metadata
        to_rank: The destination rank whose SDMA queue should be drained

    Example:
        >>> @triton.jit
        >>> def kernel(src, dst, heap_bases, copy_engine_ctx):
        >>>     # Submit SDMA operations
        >>>     iris.put(
        >>>         src, dst, 0, 1, heap_bases, mask=mask,
        >>>         copy_engine_ctx=copy_engine_ctx, use_copy_engine=True, contiguous_copy=True
        >>>     )
        >>>     # Wait for completion
        >>>     iris.quiet(copy_engine_ctx, 1)
    """
    # Extract queue pointers from context
    # Context layout: [queue_buf, rptr, wptr, doorbell, cached_wptr, committed_wptr]
    handle = copy_engine_ctx + (sdma_utils.sdma_ep.QUEUE_DEVICE_CTX_SIZE * to_rank)
    read_ptr = tl.load(handle + 1).to(tl.pointer_type(tl.uint64))
    committed_wptr = tl.load(handle + 5).to(tl.pointer_type(tl.uint64))

    # Read current committed write pointer (all submitted packets from all blocks)
    target = tl.load(committed_wptr, cache_modifier=".cv", volatile=True)

    # Poll until hardware read pointer catches up
    while tl.load(read_ptr, cache_modifier=".cv", volatile=True) < target:
        pass


@triton.jit
def _load_queue_ctx(copy_engine_ctx, to_rank):
    """Unpack the SDMA queue context of ``to_rank``.

    Returns:
        (queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr)
    """
    ctx = copy_engine_ctx + (sdma_utils.sdma_ep.QUEUE_DEVICE_CTX_SIZE * to_rank)
    queue_ptr_u32 = tl.load(ctx + 0).to(tl.pointer_type(tl.uint32))
    read_ptr = tl.load(ctx + 1).to(tl.pointer_type(tl.uint64))
    write_ptr = tl.load(ctx + 2).to(tl.pointer_type(tl.uint64))
    doorbell_ptr = tl.load(ctx + 3).to(tl.pointer_type(tl.uint64))
    cached_write_ptr = tl.load(ctx + 4).to(tl.pointer_type(tl.uint64))
    committed_write_ptr = tl.load(ctx + 5).to(tl.pointer_type(tl.uint64))
    return queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr


@triton.jit
def _place_tile_copies(
    queue_ptr_u32,
    first_copy_offset_bytes,
    from_base_val,
    to_base_val,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    transfer_start,
    transfer_count,
    stride_n_bytes,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    MAX_TILES: tl.constexpr,
):
    """Place ``transfer_count`` SUB_WINDOW_COPY packets, back to back, starting at ``first_copy_offset_bytes``.

    Transfer ``i`` is read from the metadata arrays at ``transfer_start + i``. Its source and destination
    are ``from_base_val`` / ``to_base_val`` plus ``row_offset * src_pitch + col_offset * stride_n_bytes``.
    The caller must have reserved ``transfer_count * COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES`` bytes in the queue.
    """
    copy_packet_bytes = sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    for i in range(MAX_TILES):
        if i < transfer_count:
            transfer_idx = transfer_start + i
            row_offset = tl.load(transfer_row_offsets + transfer_idx)
            col_offset = tl.load(transfer_col_offsets + transfer_idx)
            width_bytes = tl.load(transfer_width_bytes + transfer_idx)
            height = tl.load(transfer_heights + transfer_idx)
            byte_offset = (row_offset.to(tl.uint64) * src_pitch) + (col_offset.to(tl.uint64) * stride_n_bytes)
            sdma_utils.place_sub_window_copy_packet(
                queue_ptr_u32,
                first_copy_offset_bytes + i * copy_packet_bytes,
                from_base_val + byte_offset,
                to_base_val + byte_offset,
                tile_width=width_bytes,
                tile_height=height,
                src_buffer_pitch=src_pitch,
                dst_buffer_pitch=dst_pitch,
                src_x=0,
                src_y=0,
                dst_x=0,
                dst_y=0,
            )


@triton.jit
def put_tile_signal(
    from_ptr,
    to_ptr,
    from_rank,
    to_rank,
    heap_bases,
    copy_engine_ctx: tl.tensor,
    flag_ptr,
    flag_value,
    width_bytes: tl.constexpr,
    height: tl.constexpr,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    hint: tl.constexpr = None,
):
    """
    Combines a 2D tile copy (put) with an atomic_add signal in one SDMA submission.

    Takes explicit dimensions instead of a mask, allowing arbitrarily large tiles
    without hitting Triton's tensor size limit.

    Args:
        from_ptr: Source base pointer (scalar) in current rank's local memory
        to_ptr: Destination base pointer (scalar) - will be translated to to_rank's address space
        from_rank: Current rank ID
        to_rank: Remote rank ID to write to
        heap_bases: Array of heap base addresses for all ranks
        copy_engine_ctx: Copy engine context for SDMA operations
        flag_ptr: Pointer to flag location for signaling
        flag_value: Value to atomically add to flag (typically 1)
        width_bytes: Width of the tile in bytes
        height: Height of the tile in rows
        src_pitch: Source row stride in bytes
        dst_pitch: Destination row stride in bytes
        hint: Vectorization hint for translated pointers

    Returns:
        None

    Example:
        >>> @triton.jit
        >>> def kernel(A_sharded, staged_a, flags, heap_bases, ctx):
        >>>     iris.put_tile_signal(
        >>>         src_ptr, dst_ptr, 0, 1, heap_bases, ctx, flags, 1,
        >>>         width_bytes=1024, height=256,
        >>>         src_pitch=stride_am * 2, dst_pitch=stride_sa_m * 2
        >>>     )
    """
    # Translate destination pointers
    translated_to_ptr = __translate(to_ptr, from_rank, to_rank, heap_bases, hint)
    translated_flag_ptr = __translate(flag_ptr, from_rank, to_rank, heap_bases, hint)

    # Get copy engine context for target rank
    queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr = _load_queue_ctx(
        copy_engine_ctx, to_rank
    )

    # Extract addresses (scalar pointers)
    src_ptr_val = from_ptr.to(tl.uint64)
    dst_ptr_val = translated_to_ptr.to(tl.uint64)
    flag_dst_ptr_val = translated_flag_ptr.to(tl.uint64)

    # Reserve space for BOTH packets: SUB_WINDOW_COPY + ATOMIC
    copy_packet_bytes = sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    atomic_packet_bytes = sdma_utils.sdma_ep.ATOMIC_COMMAND_BYTES
    command_in_bytes = copy_packet_bytes + atomic_packet_bytes

    # Acquire space in queue
    base, offset = sdma_utils.acquire_fadd(
        queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr, command_in_bytes
    )

    # Write padding NOPs if we wrapped around
    sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)

    packet_offset_bytes = base + offset
    sdma_utils.place_sub_window_copy_packet(
        queue_ptr_u32,
        packet_offset_bytes,
        src_ptr_val,
        dst_ptr_val,
        tile_width=width_bytes,
        tile_height=height,
        src_buffer_pitch=src_pitch,
        dst_buffer_pitch=dst_pitch,
        src_x=0,
        src_y=0,
        dst_x=0,
        dst_y=0,
    )
    sdma_utils.place_atomic_add_packet(
        queue_ptr_u32,
        packet_offset_bytes + copy_packet_bytes,  # After SUB_WINDOW_COPY packet
        flag_dst_ptr_val,
        flag_value,
        translated_flag_ptr.dtype.element_ty.primitive_bitwidth == 64,  # ATOMIC width follows the flag's dtype
    )

    pending_wptr = base + offset + command_in_bytes
    sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr)


@triton.jit
def wait_then_put_tile(
    from_ptr,
    to_ptr,
    from_rank,
    to_rank,
    heap_bases,
    copy_engine_ctx: tl.tensor,
    wait_flag_ptr,
    wait_value,
    width_bytes: tl.constexpr,
    height: tl.constexpr,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    hint: tl.constexpr = None,
):
    """
    Enqueue a POLL_REGMEM followed by a 2D SUB_WINDOW_COPY in one SDMA submission.

    This is the device-side counterpart to the host wait-then-put-tile path.
    The SDMA queue waits on a local flag and performs the copy autonomously
    after the producer has completed the corresponding batch.

    Like put_tile_signal(), tiles are described by explicit dimensions instead of a pointer block, so
    they are not limited by Triton's tensor size limit.

    Args:
        from_ptr: Source base pointer (scalar) in current rank's local memory
        to_ptr: Destination base pointer (scalar) - will be translated to to_rank's address space
        from_rank: Current rank ID
        to_rank: Remote rank ID to write to
        heap_bases: Array of heap base addresses for all ranks
        copy_engine_ctx: Copy engine context for SDMA operations
        wait_flag_ptr: Local flag the SDMA queue polls before copying
        wait_value: Value the flag must reach before the copy starts
        width_bytes: Width of the tile in bytes
        height: Height of the tile in rows
        src_pitch: Source row stride in bytes
        dst_pitch: Destination row stride in bytes
        hint: Vectorization hint for translated pointers

    Returns:
        None
    """
    translated_to_ptr = __translate(to_ptr, from_rank, to_rank, heap_bases, hint)

    queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr = _load_queue_ctx(
        copy_engine_ctx, to_rank
    )

    poll_packet_bytes = sdma_utils.POLL_REGMEM_COMMAND_BYTES
    copy_packet_bytes = sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    command_in_bytes = poll_packet_bytes + copy_packet_bytes

    base, offset = sdma_utils.acquire_fadd(
        queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr, command_in_bytes
    )
    sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)

    packet_offset_bytes = base + offset
    sdma_utils.place_poll_regmem_packet(
        queue_ptr_u32,
        packet_offset_bytes,
        wait_flag_ptr.to(tl.uint64),
        wait_value,
    )
    sdma_utils.place_sub_window_copy_packet(
        queue_ptr_u32,
        packet_offset_bytes + poll_packet_bytes,
        from_ptr.to(tl.uint64),
        translated_to_ptr.to(tl.uint64),
        tile_width=width_bytes,
        tile_height=height,
        src_buffer_pitch=src_pitch,
        dst_buffer_pitch=dst_pitch,
        src_x=0,
        src_y=0,
        dst_x=0,
        dst_y=0,
    )

    pending_wptr = base + offset + command_in_bytes
    sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr)


@triton.jit
def wait_then_put_tile_batch(
    from_base_ptr,
    to_base_ptr,
    from_rank,
    to_rank,
    heap_bases,
    copy_engine_ctx: tl.tensor,
    wait_flag_ptr,
    wait_value,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    transfer_start,
    transfer_count,
    stride_n_bytes,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    MAX_TILES: tl.constexpr,
    hint: tl.constexpr = None,
):
    """
    Enqueue one POLL_REGMEM followed by many 2D SUB_WINDOW_COPY packets.

    Batched form of wait_then_put_tile(): one wait, then ``transfer_count`` tiles described by metadata arrays.

    The copy list is provided as flattened metadata arrays plus a per-wave
    start/count pair so that an entire wave is submitted with one queue
    reservation and one doorbell ring.

    Args:
        from_base_ptr: Source base pointer (scalar) in current rank's local memory
        to_base_ptr: Destination base pointer (scalar) - will be translated to to_rank's address space
        from_rank: Current rank ID
        to_rank: Remote rank ID to write to
        heap_bases: Array of heap base addresses for all ranks
        copy_engine_ctx: Copy engine context for SDMA operations
        wait_flag_ptr: Local flag the SDMA queue polls before copying
        wait_value: Value the flag must reach before the copies start
        transfer_row_offsets: Per-transfer row offsets (rows, indexed by transfer_start + i)
        transfer_col_offsets: Per-transfer column offsets (scaled by stride_n_bytes)
        transfer_width_bytes: Per-transfer tile width in bytes
        transfer_heights: Per-transfer tile height in rows
        transfer_start: Index of the first transfer in the metadata arrays
        transfer_count: Number of transfers to enqueue (must be <= MAX_TILES)
        stride_n_bytes: Byte stride of one column step in the source/destination buffers
        src_pitch: Source row stride in bytes
        dst_pitch: Destination row stride in bytes
        MAX_TILES: Compile-time upper bound on transfer_count (loop trip count)
        hint: Vectorization hint for translated pointers

    Returns:
        None
    """
    translated_to_base_ptr = __translate(to_base_ptr, from_rank, to_rank, heap_bases, hint)

    queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr = _load_queue_ctx(
        copy_engine_ctx, to_rank
    )

    poll_packet_bytes = sdma_utils.POLL_REGMEM_COMMAND_BYTES
    copy_packet_bytes = sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    command_in_bytes = poll_packet_bytes + transfer_count * copy_packet_bytes

    base, offset = sdma_utils.acquire_fadd(
        queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr, command_in_bytes
    )
    sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)

    packet_offset_bytes = base + offset
    sdma_utils.place_poll_regmem_packet(
        queue_ptr_u32,
        packet_offset_bytes,
        wait_flag_ptr.to(tl.uint64),
        wait_value,
    )

    _place_tile_copies(
        queue_ptr_u32,
        packet_offset_bytes + poll_packet_bytes,
        from_base_ptr.to(tl.uint64),
        translated_to_base_ptr.to(tl.uint64),
        transfer_row_offsets,
        transfer_col_offsets,
        transfer_width_bytes,
        transfer_heights,
        transfer_start,
        transfer_count,
        stride_n_bytes,
        src_pitch,
        dst_pitch,
        MAX_TILES,
    )

    pending_wptr = base + offset + command_in_bytes
    sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr)


@triton.jit
def wait_then_put_tile_signal(
    from_ptr,
    to_ptr,
    from_rank,
    to_rank,
    heap_bases,
    copy_engine_ctx: tl.tensor,
    wait_flag_ptr,
    wait_value,
    signal_flag_ptr,
    signal_value,
    width_bytes: tl.constexpr,
    height: tl.constexpr,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    hint: tl.constexpr = None,
):
    """
    Enqueue POLL_REGMEM + 2D SUB_WINDOW_COPY + ATOMIC in one SDMA submission.

    This is the device-side counterpart to host-side wait/copy/signal flows and is
    useful for marking receiver-visible completion after the final copy in a queue.

    Args:
        from_ptr: Source base pointer (scalar) in current rank's local memory
        to_ptr: Destination base pointer (scalar) - will be translated to to_rank's address space
        from_rank: Current rank ID
        to_rank: Remote rank ID to write to
        heap_bases: Array of heap base addresses for all ranks
        copy_engine_ctx: Copy engine context for SDMA operations
        wait_flag_ptr: Local flag the SDMA queue polls before copying
        wait_value: Value the flag must reach before the copy starts
        signal_flag_ptr: Flag on to_rank atomically incremented after the copy
        signal_value: Value to atomically add to the signal flag (typically 1)
        width_bytes: Width of the tile in bytes
        height: Height of the tile in rows
        src_pitch: Source row stride in bytes
        dst_pitch: Destination row stride in bytes
        hint: Vectorization hint for translated pointers

    Returns:
        None
    """
    translated_to_ptr = __translate(to_ptr, from_rank, to_rank, heap_bases, hint)
    translated_signal_ptr = __translate(signal_flag_ptr, from_rank, to_rank, heap_bases, hint)

    queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr = _load_queue_ctx(
        copy_engine_ctx, to_rank
    )

    poll_packet_bytes = sdma_utils.POLL_REGMEM_COMMAND_BYTES
    copy_packet_bytes = sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    atomic_packet_bytes = sdma_utils.sdma_ep.ATOMIC_COMMAND_BYTES
    command_in_bytes = poll_packet_bytes + copy_packet_bytes + atomic_packet_bytes

    base, offset = sdma_utils.acquire_fadd(
        queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr, command_in_bytes
    )
    sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)

    packet_offset_bytes = base + offset
    sdma_utils.place_poll_regmem_packet(
        queue_ptr_u32,
        packet_offset_bytes,
        wait_flag_ptr.to(tl.uint64),
        wait_value,
    )
    sdma_utils.place_sub_window_copy_packet(
        queue_ptr_u32,
        packet_offset_bytes + poll_packet_bytes,
        from_ptr.to(tl.uint64),
        translated_to_ptr.to(tl.uint64),
        tile_width=width_bytes,
        tile_height=height,
        src_buffer_pitch=src_pitch,
        dst_buffer_pitch=dst_pitch,
        src_x=0,
        src_y=0,
        dst_x=0,
        dst_y=0,
    )
    sdma_utils.place_atomic_add_packet(
        queue_ptr_u32,
        packet_offset_bytes + poll_packet_bytes + copy_packet_bytes,
        translated_signal_ptr.to(tl.uint64),
        signal_value,
        translated_signal_ptr.dtype.element_ty.primitive_bitwidth == 64,  # ATOMIC width follows the flag's dtype
    )

    pending_wptr = base + offset + command_in_bytes
    sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr)


@triton.jit
def wait_then_put_tile_batch_signal(
    from_base_ptr,
    to_base_ptr,
    from_rank,
    to_rank,
    heap_bases,
    copy_engine_ctx: tl.tensor,
    wait_flag_ptr,
    wait_value,
    signal_flag_ptr,
    signal_value,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    transfer_start,
    transfer_count,
    stride_n_bytes,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    MAX_TILES: tl.constexpr,
    hint: tl.constexpr = None,
):
    """
    Enqueue one POLL_REGMEM, many 2D SUB_WINDOW_COPY packets, and one ATOMIC.

    Batched variant of wait_then_put_tile_signal(): the copy list comes from flattened
    metadata arrays plus a start/count pair, and one signal is raised after the last copy.

    Args:
        from_base_ptr: Source base pointer (scalar) in current rank's local memory
        to_base_ptr: Destination base pointer (scalar) - will be translated to to_rank's address space
        from_rank: Current rank ID
        to_rank: Remote rank ID to write to
        heap_bases: Array of heap base addresses for all ranks
        copy_engine_ctx: Copy engine context for SDMA operations
        wait_flag_ptr: Local flag the SDMA queue polls before copying
        wait_value: Value the flag must reach before the copies start
        signal_flag_ptr: Flag on to_rank atomically incremented after the last copy
        signal_value: Value to atomically add to the signal flag (typically 1)
        transfer_row_offsets: Per-transfer row offsets (rows, indexed by transfer_start + i)
        transfer_col_offsets: Per-transfer column offsets (scaled by stride_n_bytes)
        transfer_width_bytes: Per-transfer tile width in bytes
        transfer_heights: Per-transfer tile height in rows
        transfer_start: Index of the first transfer in the metadata arrays
        transfer_count: Number of transfers to enqueue (must be <= MAX_TILES)
        stride_n_bytes: Byte stride of one column step in the source/destination buffers
        src_pitch: Source row stride in bytes
        dst_pitch: Destination row stride in bytes
        MAX_TILES: Compile-time upper bound on transfer_count (loop trip count)
        hint: Vectorization hint for translated pointers

    Returns:
        None
    """
    translated_to_base_ptr = __translate(to_base_ptr, from_rank, to_rank, heap_bases, hint)
    translated_signal_ptr = __translate(signal_flag_ptr, from_rank, to_rank, heap_bases, hint)

    queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr = _load_queue_ctx(
        copy_engine_ctx, to_rank
    )

    poll_packet_bytes = sdma_utils.POLL_REGMEM_COMMAND_BYTES
    copy_packet_bytes = sdma_utils.sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    atomic_packet_bytes = sdma_utils.sdma_ep.ATOMIC_COMMAND_BYTES
    command_in_bytes = poll_packet_bytes + transfer_count * copy_packet_bytes + atomic_packet_bytes

    base, offset = sdma_utils.acquire_fadd(
        queue_ptr_u32, read_ptr, write_ptr, doorbell_ptr, cached_write_ptr, committed_write_ptr, command_in_bytes
    )
    sdma_utils.place_nop_packet(queue_ptr_u32, base, offset)

    packet_offset_bytes = base + offset
    sdma_utils.place_poll_regmem_packet(
        queue_ptr_u32,
        packet_offset_bytes,
        wait_flag_ptr.to(tl.uint64),
        wait_value,
    )

    _place_tile_copies(
        queue_ptr_u32,
        packet_offset_bytes + poll_packet_bytes,
        from_base_ptr.to(tl.uint64),
        translated_to_base_ptr.to(tl.uint64),
        transfer_row_offsets,
        transfer_col_offsets,
        transfer_width_bytes,
        transfer_heights,
        transfer_start,
        transfer_count,
        stride_n_bytes,
        src_pitch,
        dst_pitch,
        MAX_TILES,
    )

    sdma_utils.place_atomic_add_packet(
        queue_ptr_u32,
        packet_offset_bytes + poll_packet_bytes + transfer_count * copy_packet_bytes,
        translated_signal_ptr.to(tl.uint64),
        signal_value,
        translated_signal_ptr.dtype.element_ty.primitive_bitwidth == 64,  # ATOMIC width follows the flag's dtype
    )

    pending_wptr = base + offset + command_in_bytes
    sdma_utils.submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr)
