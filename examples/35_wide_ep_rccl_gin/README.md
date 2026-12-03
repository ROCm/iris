# Wide expert parallelism with RCCL GIN

A prototype of native wide-EP MoE dispatch and combine in Iris, spanning fabric
domains: load/store within one, RCCL GIN between them. On standalone nodes
linked by RDMA NICs, as on the MI355X systems this was validated on, a fabric
domain is one node. Experts are sharded over every GPU. Each token travels once to
each rank that owns one of its top-k experts, and the partial results come back
the same way. The API follows DeepEP's normal mode:

```python
import iris
from iris.experimental.wide_ep import WideEPBuffer

# after dist.init_process_group (gloo is enough); the heap is one RCCL window
ctx = iris.iris(heap_size, engines=("rdma",), rdma_backend="rccl_gin")
buf = WideEPBuffer(ctx, num_experts, hidden, max_tokens, topk)

recv_x, recv_expert, recv_weight, handle = buf.dispatch(x, topk_idx, topk_weights)
y = run_my_experts(recv_x, recv_expert, recv_weight)  # [rows, hidden], weighted, summed per row
out = buf.combine(y, handle)  # [tokens, hidden]
```

## How it works

The model is described in
[RCCL GIN and Wide Expert Parallelism](../../docs/conceptual/rccl-gin.md):
how a kernel picks load/store or GIN for each destination, memory ordering, and
how the wide-EP buffer sends and completes each exchange.

## Requirements

See the docs page's
[Requirements](../../docs/conceptual/rccl-gin.md#requirements), which lists
each one with the error it produces when unmet. The commands below assume a
container that meets them.

## Running

One `torchrun` per node:

```bash
# inside a container that meets the Requirements
export NCCL_GIN_TYPE=2 NCCL_CUMEM_ENABLE=1 NCCL_DMABUF_ENABLE=1
export NCCL_SOCKET_IFNAME=eno0 GLOO_SOCKET_IFNAME=eno0
torchrun --nnodes 2 --node_rank $NODE --nproc_per_node 8 \
    --master_addr $HEAD --master_port 29500 \
    examples/35_wide_ep_rccl_gin/gin_smoke.py      # transport check
torchrun ... examples/35_wide_ep_rccl_gin/example_run.py   # MoE layer, checked + timed
```

`gin_smoke.py` runs an all-to-all of tagged blocks over both paths.
`example_run.py` runs MoE steps and checks them against a reference that each
rank computes alone. Expert weights come from a seed, so no communication is
needed for the reference.

## Status

Prototype, validated on 2 nodes of 8 MI355X each (gfx950, AMD Pensando Pollara
NICs), with ROCm 10.1 and its own RCCL 2.30.7, torch 2.14 and Triton 3.8:

| run | ranks | result |
| --- | --- | --- |
| `gin_smoke.py` | 2 x 8, 2 x 2 | PASS (8 direct + 8 GIN peers per rank at 16 ranks) |
| `example_run.py` 64 experts, top-8, 512 tok, hidden 2048 | 2 x 8 | PASS, max abs err 6.9e-3 vs fp32 reference |

On the 2 x 8 run, half of each rank's token copies cross nodes. Untuned timing
for 14.2 MB of token data per rank each way: dispatch 1.14 ms, combine 0.36 ms.
Both figures include host-side layout and synchronisation in `dispatch` (see
Known limitations), so they overstate the communication cost; the split
between that, the copy kernels and GIN delivery has not been measured.

Without a GIN backend (no RDMA NIC, as on CI runners), the backend still works
when every rank is in one load/store team, as on one node. The load/store tests
then run and the GIN tests skip. RCCL itself refuses the device API across nodes
without GIN.

### Known limitations

- **Wide-EP does not flush, by design.** A receiver's signal is the
  completion, and a send slot is only rewritten after its destination has
  replied, which proves the NIC has read it. `rccl_gin.flush` and
  `flush_timeout` are there for code that reuses a source buffer without such
  a reply.
- **`dispatch` synchronises with the host twice:** once to lay out tokens
  (`nonzero`) and once to read the received counts. Each receive slot is sized
  for the full `max_tokens`. DeepEP's low-latency mode avoids both, and so
  could this.
- **One GIN put per destination, issued from one workgroup, on one GIN
  context.** Large messages would benefit from chunking across contexts and
  NICs.
- **Validated on the proxy backend.** The GPU writes descriptors and a CPU
  thread posts the RDMA. RCCL's rocSHMEM-GDA backend (`NCCL_GIN_TYPE=6`)
  removes that hop and works through the same shim with no change, given an
  RCCL built with `-DENABLE_ROCSHMEM_GIN=ON` that includes
  ROCm/rocm-systems#14034 and #14219 (RCCL `develop`; the RCCL 2.30.7 in
  ROCm 10.1 predates them). Its GIN contexts share one queue pair per peer
  unless `NCCL_GIN_NCONNECTIONS` is raised.
- **Forwarded slots are copied twice.** On a rail-only fabric a slot for
  another rail is packed into the send buffer, then copied to the forwarder's
  staging slot; packing it there directly would save the copy.
- **The heap cannot grow.** It is one RCCL window of `heap_size`.
