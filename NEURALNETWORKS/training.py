
def calculate_loss(network, X, y):

    predictions = [
        network(x)
        for x in X
    ]

    losses = [
        (prediction - target) ** 2
        for prediction, target in zip(predictions, y)
    ]

    # Mean squared error
    total_loss = sum(losses) / len(losses)

    return total_loss, predictions


def train(
    network,
    X,
    y,
    epochs=1000,
    learning_rate=0.05
):

    loss_history = []
    gradient_history = []

    for epoch in range(epochs):

        # Reset all parameter gradients
        network.zero_grad()

        # Forward pass and loss
        loss, predictions = calculate_loss(network, X, y)

        # Backpropagation
        loss.backward()

        # Measure gradient magnitude
        gradient_norm = sum(
            parameter.grad ** 2
            for parameter in network.parameters()
        ) ** 0.5

        # Gradient descent
        for parameter in network.parameters():

            parameter.data -= (
                learning_rate * parameter.grad
            )

        # Store training information
        loss_history.append(loss.data)
        gradient_history.append(gradient_norm)

        if epoch % 100 == 0:

            print(
                f"Epoch: {epoch:4d} | "
                f"Loss: {loss.data:.6f} | "
                f"Gradient: {gradient_norm:.6f}"
            )

    return loss_history, gradient_history


def evaluate(network, X, y):

    predictions = [
        network(x).data
        for x in X
    ]

    correct = 0

    for prediction, target in zip(predictions, y):

        predicted_class = 1 if prediction >= 0 else -1

        if predicted_class == target:
            correct += 1

    accuracy = correct / len(y) * 100

    return predictions, accuracy
