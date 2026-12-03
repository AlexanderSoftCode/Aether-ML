import numpy as np

import aether.config as config
import aether.custom_kernels.relu_kernel as gpu_relu
from aether.base import Layer


def _require_output_cache(layer):
    if layer.output is None:
        raise RuntimeError(
            f"[aether] {type(layer).__name__}.backward() called without a preceding "
            "training=True forward pass."
        )


class ReLU(Layer):
    """Rectified Linear Unit activation function: `f(x) = max(0, x)`."""
    def __init__(self):
        super().__init__()
        self.output = None
        self.forward = self._forward_fallback
        self.backward = self._backward_fallback

    def _compile_for_device(self, device):
        """Triggered by Model.to(device) to map low-level hardware paths"""
        # Forward has no GPU kernel: maximum already runs at memory bandwidth.
        self.forward = self._forward_fallback
        if device == 'cupy' and gpu_relu.is_gpu_relu_backward_available():
            self.backward = self._backward_gpu
        else:
            self.backward = self._backward_fallback

    def _forward_fallback(self, inputs, training):
        xp = config.get_array_module(inputs)
        output = xp.maximum(0, inputs)
        self.output = output if training else None
        return output

    def _backward_gpu(self, dvalues):
        _require_output_cache(self)
        # One pass instead of a bool mask plus a mixed-dtype multiply. A select, so a
        # NaN gradient at an inactive unit becomes 0 rather than NaN * 0.
        self.dinputs = gpu_relu.relu_backward(dvalues, self.output)
        return self.dinputs

    def _backward_fallback(self, dvalues):
        _require_output_cache(self)
        xp = config.get_array_module(dvalues)
        self.dinputs = xp.where(self.output > 0, dvalues, dvalues.dtype.type(0))
        return self.dinputs

@config.fuse_kernel()
def _fused_leaky_relu_forward(x, alpha):
    return config.cp.maximum(0, x) + alpha * config.cp.minimum(0, x)

@config.fuse_kernel()
def _fused_leaky_relu_backward(dvalues, output, alpha):
    # ROCm/HIP Workaround: Comparing fusion variables against raw Python literals
    # (e.g., output > 0) causes a type-guessing bug in modern NumPy environments,
    # throwing an AttributeError on AMD architectures during the AST trace.
    # Generating a zero scalar explicitly typed by multiplying 'alpha * 0'
    # ensures variable-to-variable comparison, bypassing weak type-promotion logic
    # and compiling cleanly into a branchless SIMD loop on both CUDA and HIP stacks.
    fused_zero = alpha * 0
    result = dvalues * (1.0 - (output <= fused_zero) * (1.0 - alpha))
    return result.astype(dvalues.dtype)

class LeakyReLU(Layer):
    """Leaky Rectified Linear Unit activation: `f(x) = max(alpha * x, x)`.

    Allows a small, non-zero gradient when the unit is inactive to prevent
    dying neurons.

    Parameters
    ----------
    alpha : float, default=0.01
        Slope coefficient for negative input values.
    """

    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha
        self.output = None
        self.precision_policy = config.DTypePolicy(compute_dtype=None)
        self._alpha_compute = self.precision_policy.cast_to_compute(np.float32(self.alpha))

        self.forward = self._forward_fallback
        self.backward = self._backward_fallback

    def _apply_precision(self, policy):
        """Called on Model.set_precision(); re-derives alpha in the active compute dtype."""
        self.precision_policy = policy or config.DTypePolicy()
        self._alpha_compute = self.precision_policy.cast_to_compute(np.float32(self.alpha))

    def _compile_for_device(self, device):
        """Triggered by Model.to(device) to map low-level hardware paths"""
        if device == 'cupy' and _fused_leaky_relu_forward is not None and _fused_leaky_relu_backward is not None:
            self.forward = self._forward_gpu
            self.backward = self._backward_gpu
        else:
            self.forward = self._forward_fallback
            self.backward = self._backward_fallback

    def _forward_gpu(self, inputs, training):
        output = _fused_leaky_relu_forward(inputs, self._alpha_compute)
        self.output = output if training else None
        return output

    def _backward_gpu(self, dvalues):
        _require_output_cache(self)
        self.dinputs = _fused_leaky_relu_backward(dvalues, self.output, self._alpha_compute)
        return self.dinputs

    def _forward_fallback(self, inputs, training):
        xp = config.get_array_module(inputs)
        output = xp.maximum(0, inputs) + self.alpha * xp.minimum(0, inputs)
        self.output = output if training else None
        return output

    def _backward_fallback(self, dvalues):
        _require_output_cache(self)
        self.dinputs = dvalues * (1.0 - (self.output <= 0) * (1.0 - self.alpha))
        return self.dinputs

    def get_config(self):
        return {
            "alpha": self.alpha,
        }

class SoftMax(Layer):
    """Softmax activation layer for multiclass probability distributions.

    Applies the normalized exponential function along axis 1 using row-wise
    maximum subtraction for numerical stability. Always computes in float32
    precision to prevent exponentiation overflow and underflow.

    Notes
    -----
    - Expected input shape: ``(batch_size, n_classes)``
    - Output shape: ``(batch_size, n_classes)``
    - Precision policy: Exempt from mixed-precision downcasting; forces
      intermediate arrays and outputs to ``float32``.
    """
    _precision_exempt = True
    def forward(self, inputs, training=False):
        xp = config.get_array_module(inputs)

        if inputs.dtype != xp.float32:
            inputs = inputs.astype(xp.float32, copy=False)

        exp_values = xp.exp(inputs - xp.max(inputs, axis=1, keepdims = True)) #e**(inputs - max(inputs by row))
        probabilities = exp_values / xp.sum(exp_values, axis=1, keepdims = True) #e**k / sum(e**k)
        self.output = probabilities

        return self.output

    # A vectorized pass of the SoftMax backwards pass
    def backward(self, dvalues):
        xp = config.get_array_module(dvalues)

        if dvalues.dtype != xp.float32:
            dvalues = dvalues.astype(xp.float32, copy=False)

        sum_dvalues_output = xp.sum(dvalues * self.output, axis = -1, keepdims=True)
        self.dinputs = self.output * (dvalues - sum_dvalues_output)
        return self.dinputs

    def predictions(self, outputs):
        xp = config.get_array_module(outputs)
        return xp.argmax(outputs, axis = 1) #return the max of the rows
