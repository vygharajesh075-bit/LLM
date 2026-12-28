
import math
import random


class Value:
    """A scalar value that tracks operations and gradients."""

    def __init__(self, data, _children=(), _op=""):

        self.data = float(data)
        self.grad = 0.0

        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

        self.label = ""

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):

        other = other if isinstance(other, Value) else Value(other)

        out = Value(
            self.data + other.data,
            (self, other),
            "+"
        )

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward

        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):

        other = other if isinstance(other, Value) else Value(other)

        out = Value(
            self.data * other.data,
            (self, other),
            "*"
        )

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward

        return out

    def __rmul__(self, other):
        return self * other

    def __pow__(self, power):

        assert isinstance(power, (int, float))

        out = Value(
            self.data ** power,
            (self,),
            f"**{power}"
        )

        def _backward():
            self.grad += (
                power * self.data ** (power - 1)
            ) * out.grad

        out._backward = _backward

        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other if isinstance(other, Value) else -other)

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return self ** -1 * other

    def tanh(self):

        x = self.data
        t = math.tanh(x)

        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t ** 2) * out.grad

        out._backward = _backward

        return out

    def backward(self):

        # Build topological order
        topo = []
        visited = set()

        def build_topo(node):

            if node not in visited:

                visited.add(node)

                for child in node._prev:
                    build_topo(child)

                topo.append(node)

        build_topo(self)

        # Start gradient
        self.grad = 1.0

        # Apply chain rule in reverse order
        for node in reversed(topo):
            node._backward()


class Neuron:

    def __init__(self, input_size):

        self.weights = [
            Value(random.uniform(-1, 1))
            for _ in range(input_size)
        ]

        self.bias = Value(0.0)

    def __call__(self, x):

        activation = self.bias

        for weight, value in zip(self.weights, x):
            activation = activation + weight * value

        return activation.tanh()

    def parameters(self):
        return self.weights + [self.bias]


class Layer:

    def __init__(self, input_size, output_size):

        self.neurons = [
            Neuron(input_size)
            for _ in range(output_size)
        ]

    def __call__(self, x):

        return [
            neuron(x)
            for neuron in self.neurons
        ]

    def parameters(self):

        params = []

        for neuron in self.neurons:
            params.extend(neuron.parameters())

        return params


class MLP:

    def __init__(self, architecture, seed=42):

        random.seed(seed)

        self.architecture = architecture
        self.layers = []

        for i in range(len(architecture) - 1):

            layer = Layer(
                architecture[i],
                architecture[i + 1]
            )

            self.layers.append(layer)

    def __call__(self, x):

        x = [
            value if isinstance(value, Value) else Value(value)
            for value in x
        ]

        for layer in self.layers:
            x = layer(x)

        return x[0] if len(x) == 1 else x

    def parameters(self):

        params = []

        for layer in self.layers:
            params.extend(layer.parameters())

        return params

    def zero_grad(self):

        for parameter in self.parameters():
            parameter.grad = 0.0

    def count_parameters(self):

        return len(self.parameters())
