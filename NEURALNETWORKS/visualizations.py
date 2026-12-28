
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch


def plot_architecture(ax, architecture):

    ax.set_title("Neural Network Architecture", fontsize=13)

    positions = []

    for layer_index, neuron_count in enumerate(architecture):

        layer_positions = []

        for neuron_index in range(neuron_count):

            x = layer_index * 2
            y = (neuron_count - 1) / 2 - neuron_index

            layer_positions.append((x, y))

            circle = Circle(
                (x, y),
                0.16,
                facecolor="skyblue",
                edgecolor="black"
            )

            ax.add_patch(circle)

        positions.append(layer_positions)

    # Draw connections
    for layer_index in range(len(positions) - 1):

        for x1, y1 in positions[layer_index]:

            for x2, y2 in positions[layer_index + 1]:

                ax.plot(
                    [x1, x2],
                    [y1, y2],
                    color="gray",
                    alpha=0.35
                )

    for i, count in enumerate(architecture):

        ax.text(
            i * 2,
            -3.2,
            f"{count} neurons",
            ha="center"
        )

    ax.set_xlim(-0.7, 6.7)
    ax.set_ylim(-3.7, 3.7)
    ax.axis("off")


def create_dashboard(
    network,
    X,
    y,
    loss_history,
    gradient_history
):

    predictions = [
        network(x).data
        for x in X
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    fig.suptitle(
        "NEUROFORGE - NEURAL NETWORK DASHBOARD",
        fontsize=18,
        fontweight="bold"
    )

    # 1. Architecture
    plot_architecture(axes[0, 0], network.architecture)

    # 2. Loss curve
    axes[0, 1].plot(loss_history)
    axes[0, 1].set_title("Training Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("MSE")
    axes[0, 1].grid(True)

    # 3. Gradient magnitude
    axes[0, 2].plot(gradient_history)
    axes[0, 2].set_title("Gradient Magnitude")
    axes[0, 2].set_xlabel("Epoch")
    axes[0, 2].set_ylabel("Gradient Norm")
    axes[0, 2].grid(True)

    # 4. Actual vs predicted
    axes[1, 0].scatter(
        y,
        predictions,
        alpha=0.6
    )

    axes[1, 0].plot(
        [-1, 1],
        [-1, 1],
        "r--"
    )

    axes[1, 0].set_title("Actual vs Predicted")
    axes[1, 0].set_xlabel("Actual")
    axes[1, 0].set_ylabel("Predicted")
    axes[1, 0].grid(True)

    # 5. Weight distribution
    weights = [
        parameter.data
        for layer in network.layers
        for neuron in layer.neurons
        for parameter in neuron.weights
    ]

    axes[1, 1].hist(weights, bins=20)
    axes[1, 1].set_title("Weight Distribution")
    axes[1, 1].set_xlabel("Weight Value")
    axes[1, 1].set_ylabel("Frequency")

    # 6. Model summary
    summary = (
        f"Architecture: {network.architecture}\n\n"
        f"Layers: {len(network.layers)}\n"
        f"Parameters: {network.count_parameters()}\n\n"
        f"Final Loss: {loss_history[-1]:.6f}\n"
        f"Final Gradient: {gradient_history[-1]:.6f}"
    )

    axes[1, 2].text(
        0.08,
        0.5,
        summary,
        fontsize=12,
        va="center"
    )

    axes[1, 2].set_title("Model Summary")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.show()


def plot_parameters(network):

    layer_count = len(network.layers)

    fig, axes = plt.subplots(
        1,
        layer_count,
        figsize=(5 * layer_count, 4)
    )

    if layer_count == 1:
        axes = [axes]

    for i, layer in enumerate(network.layers):

        weight_matrix = [
            [weight.data for weight in neuron.weights]
            for neuron in layer.neurons
        ]

        image = axes[i].imshow(
            weight_matrix,
            cmap="coolwarm",
            aspect="auto"
        )

        axes[i].set_title(f"Layer {i + 1} Weights")
        axes[i].set_xlabel("Input Neurons")
        axes[i].set_ylabel("Output Neurons")

        fig.colorbar(image, ax=axes[i])

    plt.tight_layout()
    plt.show()

    # Print weights and biases
    print("\nLEARNED WEIGHTS AND BIASES")

    for i, layer in enumerate(network.layers):

        print(f"\nLayer {i + 1}")

        for j, neuron in enumerate(layer.neurons):

            weights = [
                round(weight.data, 4)
                for weight in neuron.weights
            ]

            print(f"Neuron {j + 1}")
            print("Weights:", weights)
            print("Bias:", round(neuron.bias.data, 4))


def plot_computation_graph(root):

    # Collect all nodes in topological order
    topo = []
    visited = set()

    def build_topo(node):

        if node not in visited:

            visited.add(node)

            for child in node._prev:
                build_topo(child)

            topo.append(node)

    build_topo(root)

    # Calculate each node's depth
    levels = {}

    for node in topo:

        if not node._prev:
            levels[node] = 0
        else:
            levels[node] = (
                max(levels[child] for child in node._prev) + 1
            )

    # Group nodes by depth
    grouped = {}

    for node in topo:

        level = levels[node]
        grouped.setdefault(level, []).append(node)

    positions = {}

    for level, nodes in grouped.items():

        for i, node in enumerate(nodes):

            positions[node] = (
                level,
                -i
            )

    fig, ax = plt.subplots(figsize=(18, 12))

    # Draw connections
    for node in topo:

        x2, y2 = positions[node]

        for child in node._prev:

            x1, y1 = positions[child]

            arrow = FancyArrowPatch(
                (x1 + 0.12, y1),
                (x2 - 0.12, y2),
                arrowstyle="->",
                mutation_scale=8,
                color="gray",
                alpha=0.5
            )

            ax.add_patch(arrow)

    # Draw nodes
    for node in topo:

        x, y = positions[node]

        label = (
            f"{node._op or 'input'}\n"
            f"data={node.data:.2f}\n"
            f"grad={node.grad:.2f}"
        )

        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=6,
            bbox=dict(
                boxstyle="round",
                facecolor="lightblue",
                edgecolor="black"
            )
        )

    ax.set_title(
        "Computation Graph - Forward and Backward Pass",
        fontsize=15
    )

    ax.axis("off")
    plt.tight_layout()
    plt.show()
