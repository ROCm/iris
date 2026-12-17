# Device Functions

```{warning}
The Gluon API is **experimental** and may undergo breaking changes in future releases.
```

Device-side functions provided by Iris Gluon for remote memory operations and atomics. These methods are part of the `IrisDeviceCtx` aggregate used within Gluon kernels.

## Initialization

### initialize
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.initialize
   :noindex:
```

## Device-initiated SDMA

Use `from iris.gluon import sdma_utils` to drive CDNA copy engines from a Gluon kernel.
Create the context with `engines=("sdma",)`. Each wave reserves and publishes its own packets.
`wave_id()` and `lane_id()` return tensors with one element per thread. Wave IDs are repeated
across the 64 lanes of each wave. Queue pointers, byte counts and addresses must be uniform
within a wave.

This example uses one CTA with one wave per destination rank, including the local rank.
Each rank provides a contiguous `src` and a symmetric `dst` with one contiguous slice per source.
Use a power-of-two group size supported by `num_warps`, such as 2, 4 or 8.

```python
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from iris.gluon import sdma_utils


@gluon.jit
def copy_to_peers(queues, src, dst, bases, rank, nbytes):
    peer = sdma_utils.wave_id()
    remote = dst.to(gl.uint64) - gl.load(bases + rank) + gl.load(bases + peer)
    sdma_utils.copy_linear(queues, peer, src.to(gl.uint64), remote + rank * nbytes, nbytes)
    handle = sdma_utils.queue_ctx(queues, peer)
    read = gl.load(handle + 1).to(gl.pointer_type(gl.uint64))
    reserved = gl.load(handle + 4).to(gl.pointer_type(gl.uint64))
    sdma_utils.quiet(read, reserved)


ctx.device_barrier()
copy_to_peers[(1,)](ctx.get_copy_engine_ctx(), src, dst, ctx.get_heap_bases(),
                    ctx.get_rank(), src.nbytes, num_warps=ctx.get_num_ranks())
ctx.device_barrier()
```

`copy_linear` submits a contiguous transfer of 1 byte through 1 GiB per wave. Keep the buffers
alive through completion. The example drains each outgoing queue before the group barrier so
each rank can then consume its incoming data.

For batched submission, reserve bytes with `acquire` (CAS) or `acquire_fadd`, emit packets at
consecutive byte offsets, then call `submit` once. The emitters support linear and sub-window
copies, atomic add and compare-and-swap, polling and NOPs. Packet writes wrap at the ring boundary.

Call the helpers with all lanes of the participating wave converged. Lane zero reserves space
and broadcasts the base to the wave. After the wave writes its packets, lane zero waits for its
turn to commit, updates the write pointer and rings the doorbell. Other waves can progress
independently. If the source is produced by other waves, synchronize those producers before
issuing the transfer. Passing a scalar peer to a multi-wave kernel submits once per wave to
that same peer.

## Memory transfer operations

### load
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.load
   :noindex:
```

### store
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.store
   :noindex:
```

### copy
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.copy
   :noindex:
```

### get
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.get
   :noindex:
```

### put
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.put
   :noindex:
```

## Atomic operations

### atomic_add
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_add
   :noindex:
```

### atomic_sub
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_sub
   :noindex:
```

### atomic_cas
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_cas
   :noindex:
```

### atomic_xchg
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_xchg
   :noindex:
```

### atomic_xor
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_xor
   :noindex:
```

### atomic_and
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_and
   :noindex:
```

### atomic_or
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_or
   :noindex:
```

### atomic_min
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_min
   :noindex:
```

### atomic_max
```{eval-rst}
.. automethod:: iris.mem.gluon.context.IrisDeviceCtx.atomic_max
   :noindex:
```

