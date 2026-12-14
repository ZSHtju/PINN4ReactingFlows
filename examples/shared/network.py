"""Feedforward and gated networks with optional random weight factorization."""

from typing import Callable, Dict, List, Optional, Tuple, Union

from deepxde import config
from deepxde.nn import activations, initializers
from deepxde.nn.pytorch.nn import NN
import torch
from torch import Tensor
from torch.nn.parameter import Parameter
from torch.nn import functional as F
from torch.nn import init
from torch.nn.modules import Module


class WeightFactorizedLinear(Module):
    """Linear layer with optional row-wise factorization W = diag(s) V.

    See https://doi.org/10.48550/arXiv.2210.01274 and
    https://doi.org/10.48550/arXiv.2308.08468.
    """

    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        kernel_initializer: Callable = init.xavier_normal_,
        weight_fact: Union[None, Dict[str, float]] = None,
    ) -> None:
        local_device = device if device is not None else torch.get_default_device()
        local_dtype = dtype if dtype is not None else torch.get_default_dtype()
        factory_kwargs = {"device": local_device, "dtype": local_dtype}
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.kernel_initializer = kernel_initializer
        self.weight_fact = weight_fact

        if weight_fact is None:
            self.weight = Parameter(torch.empty((out_features, in_features), **factory_kwargs))
            kernel_initializer(self.weight)
            self.register_parameter("weight_s", None)
            self.register_parameter("weight_v", None)
        else:
            # Initialize W first so factorization preserves the chosen initializer.
            weight = torch.empty((out_features, in_features), **factory_kwargs)
            kernel_initializer(weight)

            # Each output neuron starts with a log-normal scale.
            mean = weight_fact["mean"]
            std = weight_fact["std"]
            weight_s = torch.empty((out_features,), device=local_device, dtype=local_dtype).normal_(
                mean, std
            )
            weight_s = torch.exp(weight_s)

            weight_v = weight / weight_s[:, None]

            self.weight_s = Parameter(weight_s)
            self.weight_v = Parameter(weight_v)
            self.register_parameter("weight", None)

        if bias:
            self.bias = Parameter(torch.empty(out_features, **factory_kwargs))
            init.zeros_(self.bias)
        else:
            self.register_parameter("bias", None)

    def forward(self, input: Tensor) -> Tensor:
        if self.weight_fact is None:
            weight = self.weight
        else:
            weight = self.weight_s[:, None] * self.weight_v
        return F.linear(input, weight, self.bias)

    def extra_repr(self) -> str:
        return "in_features={}, out_features={}, bias={}, weight_fact={}".format(
            self.in_features, self.out_features, self.bias is not None, self.weight_fact is not None
        )


class FNN(NN):
    """Feedforward network with optional input and output transforms."""

    def __init__(
        self,
        layer_sizes: Union[List, Tuple],
        activation: Union[str, List] = "tanh",
        kernel_initializer: Union[str, Callable] = "Glorot normal",
        weight_fact: Union[None, Dict] = None,
        input_transform: Union[None, Callable] = None,
    ) -> None:

        super().__init__()

        if isinstance(activation, list):
            if not (len(layer_sizes) - 1) == len(activation):
                raise ValueError(
                    "Total number of activation functions do not match with sum of hidden layers and output layer!"
                )
            self.activation = list(map(activations.get, activation))
        else:
            self.activation = activations.get(activation)

        self.initializer = initializers.get(kernel_initializer)
        self.initializer_zero = initializers.get("zeros")
        self.weight_fact = weight_fact

        self._input_transform = input_transform
        dim_input = layer_sizes[0]

        if input_transform is not None:
            test_x = torch.randn([1, dim_input], dtype=config.real(torch))
            dim_input_transform = input_transform(test_x).shape[1]
        else:
            dim_input_transform = dim_input

        self.dim_input_transform = dim_input_transform

        self.linears = torch.nn.ModuleList()

        for i in range(1, len(layer_sizes)):
            prev_layer_size = layer_sizes[i - 1] if i != 1 else dim_input_transform
            curr_layer_size = layer_sizes[i]
            self.linears.append(
                WeightFactorizedLinear(
                    prev_layer_size,
                    curr_layer_size,
                    dtype=config.real(torch),
                    kernel_initializer=self.initializer,
                    weight_fact=weight_fact,
                )
            )

    def forward(self, inputs):
        x = inputs
        if self._input_transform is not None:
            x = self._input_transform(x)

        for j, linear in enumerate(self.linears[:-1]):
            x = (
                self.activation[j](linear(x))
                if isinstance(self.activation, list)
                else self.activation(linear(x))
            )
        x = self.linears[-1](x)

        if self._output_transform is not None:
            x = self._output_transform(inputs, x)
        return x


class ModifiedMLP(FNN):
    """Gated MLP with two input encodings shared across all hidden layers.

    See https://doi.org/10.1137/20M1318043 and https://doi.org/10.48550/arXiv.2308.08468.
    """

    def __init__(
        self,
        layer_sizes: Union[List, Tuple],
        activation: str = "tanh",
        kernel_initializer: Union[str, Callable] = "Glorot normal",
        weight_fact: Union[None, Dict] = None,
        input_transform: Union[None, Callable] = None,
    ) -> None:
        super().__init__(layer_sizes, activation, kernel_initializer, weight_fact, input_transform)

        dim_hidden = layer_sizes[1]
        for i in range(1, len(layer_sizes) - 1):
            assert layer_sizes[i] == dim_hidden, "dimension of all hidden layers should be equal."

        self.linear_u = WeightFactorizedLinear(
            self.dim_input_transform,
            dim_hidden,
            dtype=config.real(torch),
            kernel_initializer=self.initializer,
            weight_fact=weight_fact,
        )
        self.linear_v = WeightFactorizedLinear(
            self.dim_input_transform,
            dim_hidden,
            dtype=config.real(torch),
            kernel_initializer=self.initializer,
            weight_fact=weight_fact,
        )

    def forward(self, inputs):
        x = inputs
        if self._input_transform is not None:
            x = self._input_transform(x)

        u = self.activation(self.linear_u(x))
        v = self.activation(self.linear_v(x))

        # Each hidden layer gates the same two input encodings.
        for linear in self.linears[:-1]:
            gate = self.activation(linear(x))
            x = gate * u + (1 - gate) * v
        x = self.linears[-1](x)

        if self._output_transform is not None:
            x = self._output_transform(inputs, x)
        return x
