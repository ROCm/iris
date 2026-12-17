# Collective Communication Operations

Collective communication operations accessible via the `ccl` attribute on the `Iris` instance (e.g. `ctx.ccl.all_reduce(...)`).

## all_to_all
```{eval-rst}
.. automethod:: iris.host.iris.Iris.CCL.all_to_all
```

## all_gather

`Config(engine="sdma")` moves the data with the SDMA copy engines instead of compute units. The
context must be created with `engines=("sdma",)`; that only sets the copy engines up, and each call
still picks its engine (the default is `"cu"`).

```{eval-rst}
.. automethod:: iris.host.iris.Iris.CCL.all_gather
```

### SDMA send completion

With the default `async_op=False`, the submitting kernel waits for local send completion and Iris
queues a device barrier for the group. The host can continue immediately.

With `async_op=True`, the kernel only submits copies. On **every rank**, order these operations
on the same stream before reading the output or reusing in-place storage.

```python
ctx.ccl.all_gather(out, inp, group=group, async_op=True, config=Config(engine="sdma"))
# Enqueue independent work here.
ctx.sdma.wait_sent()
ctx.device_barrier(group=group)
```

Keep both tensors alive. Each peer queue increments a local counter after its last copy.
One wait covers all earlier SDMA all-gathers on the context, including submissions to other
groups. Use separate buffers for outstanding gathers and serialize submissions and waits on
one stream. Once the wait executes, a separate input can be reused. The group barrier ensures
every sender has finished before a consumer reads the result. A stream synchronization or
device barrier alone can run while the copy engines are still transferring data.

```{eval-rst}
.. automethod:: iris.host.iris.Iris.SDMA.wait_sent
```

## prepare_all_gather

```{note}
Experimental: returns a [triggered plan](plan.md), which may change between releases without deprecation.
```

```{eval-rst}
.. automethod:: iris.host.iris.Iris.CCL.prepare_all_gather
```

## all_reduce_preamble

```{note}
`all_reduce_preamble` is currently only available when using the Triton backend.
```

```{eval-rst}
.. automethod:: iris.host.iris.Iris.CCL.all_reduce_preamble
```

## all_reduce

```{note}
`all_reduce` is currently only available when using the Triton backend.
```

```{eval-rst}
.. automethod:: iris.host.iris.Iris.CCL.all_reduce
```

## reduce_scatter
```{eval-rst}
.. automethod:: iris.host.iris.Iris.CCL.reduce_scatter
```
