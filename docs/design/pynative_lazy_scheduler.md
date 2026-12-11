# PyNative LazyScheduler

LazyScheduler records the dispatch tasks produced by a PyNative workload and reuses them on repeated calls. Build with
`ENABLE_DYGE=ON` to enable the experimental runtime API on Ascend.

## Capturing a training step

Capture executes the first training step. For subsequent steps, copy new minibatch values into the captured input
tensors, then call `replay()`. Include the optimizer call inside the function passed to `capture()` so that each step
updates the weights, moments and step counter together. The following example uses the eager `mindspore.mint.optim.AdamW`
optimizer. The MS graph backend runs compiled subgraphs on a separate schedule. If a training step calls one
(for example through `nn.AdamWeightDecay`), capture executes that call once and reports that the resulting plan
cannot be replayed. Account for the parameter update performed during capture.

```python
import mindspore as ms
from mindspore import mint

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_device("Ascend", 0)

weight = ms.Parameter(mint.ones((4, 4)), name="weight")
optimizer = mint.optim.AdamW([weight], lr=0.001)


def loss_fn(batch):
    return mint.mean(mint.square(mint.matmul(batch, weight)))


grad_fn = ms.value_and_grad(loss_fn, grad_position=None, weights=optimizer.parameters)


def train_step(batch):
    loss, grads = grad_fn(batch)
    optimizer(grads)
    return loss


batch = mint.ones((8, 4))
scheduler = ms.runtime.lazy_scheduler(dynamic_shape_policy="specialize", enable_reorder=False)
first_loss = scheduler.capture(train_step, batch)
print(first_loss.item())
batch.copy_(mint.full((8, 4), 2.0))
print(scheduler.replay().item())
```

Replay reuses output wrappers. Read the scalar loss before issuing the next step if you need the loss history.

## Task boundaries

The PyNative forward executor submits operations to the frontend queue. During automatic differentiation,
`GradExecutor` sends tape construction to the bprop queue. `AutoDiff::BackPropagate` visits backward nodes and
each node's derivative implementation issues tensor operations. The capture handle follows the asynchronous tasks so
the backend dispatches they produce belong to the same step. The optimizer then issues ordinary operations, including
writes to external parameters and optimizer state. For example, AdamW increments its step tensor and the Ascend AdamW
kernel writes the parameter and moments in place.

For a fixed shape, the runtime resolves the replay boundary for each entry at capture time and checks tensor shapes
and types on replay. The training path preserves operator order and keeps external tensors and their aliases alive.
The capture report exposes `selected_device_entries`, `selected_frontend_entries` and `operator_entries`; these
allow callers to verify the boundaries actually used by a workload. Timing counters distinguish successful replays
from eager recaptures. Report the number of measured updates and replays alongside elapsed time. Synchronize the device before
reading the final elapsed time.

## Dynamic inference

Frontend replay can reuse captured dispatch work across compatible shapes. Detached specialization captures a
Frontend template and builds an independent Backend plan for a concrete input signature. Its job is published and
replayed on the capture owner thread. Symbolic inference, asynchronous specialization and ACLGraph lowering have
separate eligibility checks.
