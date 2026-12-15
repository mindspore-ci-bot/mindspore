"""Functional transforms for MSAdapter."""
from functools import wraps
from typing import Any, Dict, Optional, Sequence, Tuple, Union, Callable
import msadapter
from msadapter import Tensor
from msadapter.utils._pytree import tree_map


def functional_call(
    module: "msadapter.nn.Module",
    parameter_and_buffer_dicts: Union[Dict[str, Tensor], Sequence[Dict[str, Tensor]]],
    args: Union[Any, Tuple],
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    tie_weights: bool = True,
    strict: bool = False
):
    return module(*args, **kwargs)


def _grad_indices(positions, args):
    """Resolve negative argnums and reject duplicates before evaluating the function."""
    if any(i < -len(args) or i >= len(args) for i in positions):
        raise IndexError("argnums must index positional arguments")
    indices = tuple(i % len(args) for i in positions)
    if len(set(indices)) != len(indices):
        raise ValueError("argnums must contain unique indices")
    if not all(isinstance(args[i], Tensor) for i in indices):
        raise TypeError("grad_and_value requires Tensor arguments at the selected positions")
    return indices


def _scalar_grads(result, has_aux, targets, track):
    """Differentiate a scalar output and materialize zeros for unused arguments."""
    if has_aux and (not isinstance(result, tuple) or len(result) != 2):
        raise RuntimeError("has_aux=True requires a (value, aux) pair")
    value = result[0] if has_aux else result
    if not isinstance(value, Tensor) or value.ndim != 0:
        raise RuntimeError("grad_and_value requires a scalar Tensor output")
    if value.requires_grad:
        grads = msadapter.autograd.grad(value, targets, create_graph=track, allow_unused=True)
    else:
        grads = (None,) * len(targets)
    return tuple(g if g is not None else msadapter.zeros_like(x) for g, x in zip(grads, targets))


def grad_and_value(
    func: Callable,
    argnums: Optional[Union[int, Tuple[int, ...]]] = 0,
    has_aux: bool = False,
    weights: Optional[Union[Tensor, list[Tensor], Tuple[Tensor, ...]]] = None,
) -> Callable:
    """Return (gradients, value), even inside no_grad.

    With explicit weights, gradients are (input_grads, weight_grads).
    Use argnums=None to differentiate only the weights.
    """
    if weights is None:
        params = ()
    else:
        params = (weights,) if isinstance(weights, Tensor) else tuple(weights)
        if not params or not all(isinstance(w, Tensor) for w in params):
            raise TypeError("weights must be a Tensor or a non-empty sequence of Tensors")

    positions = (argnums,) if isinstance(argnums, int) else argnums
    if argnums is None and params:
        positions = ()
    elif not isinstance(positions, tuple) or not positions or not all(isinstance(i, int) for i in positions):
        raise TypeError("argnums must be an int or a non-empty tuple of ints")

    @wraps(func)
    def transformed(*args, **kwargs):
        indices = _grad_indices(positions, args)
        inputs = list(args)
        track = msadapter.is_grad_enabled() and any(
            isinstance(arg, Tensor) and arg.requires_grad for arg in (*args, *kwargs.values(), *params)
        )
        # Custom Function.forward runs under no_grad. Differentiate only this
        # call, without modifying the caller's leaves or accumulating .grad.
        with msadapter.enable_grad():
            for i in indices:
                x = args[i]
                inputs[i] = x.view_as(x) if track and x.requires_grad else x.detach().requires_grad_(True)
            result = func(*inputs, **kwargs)
            targets = tuple(inputs[i] for i in indices) + params
            grads = _scalar_grads(result, has_aux, targets, track)
        if not track:
            result = tree_map(lambda x: x.detach() if isinstance(x, Tensor) else x, result)
        input_grads = grads[0] if isinstance(argnums, int) else grads[:len(indices)]
        if not params:
            return input_grads, result
        weight_grads = grads[-1] if isinstance(weights, Tensor) else grads[len(indices):]
        if argnums is None:
            return weight_grads, result
        return (input_grads, weight_grads), result

    return transformed
