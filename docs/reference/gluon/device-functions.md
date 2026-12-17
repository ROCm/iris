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

Use `from iris.gluon import sdma_utils` inside a program that submits work to a CDNA copy engine.
Create the Iris context with `engines=("sdma",)` and pass `ctx.get_copy_engine_ctx()` to the kernel.
The queue selects the destination GPU. The caller supplies the local source address and the
translated destination address in bytes.

```python
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from iris.gluon import sdma_utils


@gluon.jit
def copy_to_peer(queues, src, dst, bases, rank, peer, nbytes):
    # dst is the local symmetric tensor corresponding to the peer's destination.
    remote = dst.to(gl.uint64) - gl.load(bases + rank) + gl.load(bases + peer)
    sdma_utils.copy_linear(queues, peer, src.to(gl.uint64), remote, nbytes)
    handle = sdma_utils.queue_ctx(queues, peer)
    read = gl.load(handle + 1).to(gl.pointer_type(gl.uint64))
    reserved = gl.load(handle + 4).to(gl.pointer_type(gl.uint64))
    sdma_utils.quiet(read, reserved)


# Each rank has initialized src and allocated dst on the symmetric heap.
ctx.device_barrier()
copy_to_peer[(1,)](ctx.get_copy_engine_ctx(), src, dst, ctx.get_heap_bases(),
                   ctx.get_rank(), (ctx.get_rank() + 1) % ctx.get_num_ranks(), src.nbytes,
                   num_warps=1)
ctx.device_barrier()
```

`copy_linear` submits one contiguous copy of 1 byte through 1 GiB. Keep the source and destination
alive through completion. The example drains the outgoing queue before the group barrier so that
each rank can then consume its incoming data.

For batched submission, use `acquire` or `acquire_fadd` to reserve bytes, write packets at consecutive
byte offsets, then call `submit` once. The emitters support linear and sub-window copies, atomic add
and compare-and-swap, polling and NOPs. Packet writes wrap at the ring boundary. Each call acts
once per program, including programs with multiple waves. All waves must reach `submit` together
because it uses CTA-wide barriers.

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

