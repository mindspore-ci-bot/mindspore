"""tensor op"""
import mindspore

def is_tensor(input):
    return isinstance(input, mindspore.Tensor)

def is_floating_point(input):
    if is_tensor(input):
        return input.is_floating_point()

    raise TypeError(f"is_floating_point(): argument 'input' (position 1) must be Tensor, not '{type(input).__name__}')")

def is_complex(input):
    if is_tensor(input):
        return input.is_complex()

    raise TypeError(f"is_complex(): argument 'input' (position 1) must be Tensor, not '{type(input).__name__}')")

def numel(input):
    return input.numel()

def as_tensor(data, dtype=None, **kwarg):
    return mindspore.Tensor(data, dtype)


def _foreach_copy_(self, src, non_blocking=False):
    """Copy corresponding tensors in place and return the original destination sequence.

    This is a per-tensor fallback, not a fused kernel. Broadcasting, dtype/device
    conversion and autograd follow Tensor.copy_; non_blocking is passed through.
    """
    for name, tensors in (("self", self), ("src", src)):
        if not isinstance(tensors, (list, tuple)):
            raise TypeError(f"_foreach_copy_(): {name} must be a list or tuple of Tensors")
        for index, tensor in enumerate(tensors):
            if not isinstance(tensor, mindspore.Tensor):
                raise TypeError(f"_foreach_copy_(): {name}[{index}] must be a Tensor")
    if not isinstance(non_blocking, bool):
        raise TypeError("_foreach_copy_(): non_blocking must be bool")
    if not self or not src:
        raise RuntimeError("Tensor list must have at least one tensor.")
    if len(self) != len(src):
        raise RuntimeError("Tensor lists must have the same number of tensors.")
    for destination, source in zip(self, src):
        destination.copy_(source, non_blocking=non_blocking)
    return self


__all__ = ['as_tensor', 'is_tensor', 'is_floating_point', 'is_complex', 'numel', '_foreach_copy_']
