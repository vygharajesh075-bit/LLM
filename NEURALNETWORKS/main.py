
from engine import MLP
from training import train, evaluate
from visualizations import (
    create_dashboard,
    plot_parameters,
    plot_computation_graph
)

import random


def create_dataset(samples=200, seed=42):

    rng = random.Random(seed)

    X = []
    y = []

    for _ in range(samples):

        x1 = rng.uniform(-1, 1)
        x2 = rng.uniform(-1, 1)
        x3 = rng.uniform(-1, 1)

        score = x1 ** 2 + x2 ** 2 - x3

        label = 1.0 if score > 0.2 else -1.0

        X.append([x1, x2, x3])
        y.append(label)

    return X, y


def main():

    print("=" * 50)
    print("          NEUROFORGE")
    print("     NEURAL NETWORK FROM SCRATCH")
    print("=" * 50)

    # 1. Create dataset
    X, y = create_dataset(samples=200)

    print("\nDataset created")
    print("Training examples:", len(X))
    print("Input features:", len(X[0]))

    # 2. Build neural network
    network = MLP(
        architecture=[3, 4, 4, 1],
        seed=42
    )

    print("\nNetwork architecture:", network.architecture)
    print("Total parameters:", network.count_parameters())

    # 3. Train network
    print("\nStarting training...\n")

    loss_history, gradient_history = train(
        network,
        X,
        y,
        epochs=1000,
        learning_rate=0.05
    )

    # 4. Evaluate network
    predictions, accuracy = evaluate(network, X, y)

    print("\nTraining completed!")
    print(f"Final loss: {loss_history[-1]:.6f}")
    print(f"Training accuracy: {accuracy:.2f}%")

    # 5. Display dashboard
    create_dashboard(
        network,
        X,
        y,
        loss_history,
        gradient_history
    )

    # 6. Display learned weights and biases
    plot_parameters(network)

    # 7. Build and visualize one computation graph
    graph_output = network(X[0])

    graph_output.backward()

    plot_computation_graph(graph_output)


if __name__ == "__main__":
    main()
