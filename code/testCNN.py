import numpy as np
import os
import utils

from CNNModel import CNN
from torch import optim
import torch.nn as nn
import torch

# There are three versions of MNIST dataset
dataTypes = ["digits-normal.mat", "digits-scaled.mat", "digits-jitter.mat"]

# Accuracy placeholder
accuracy = np.zeros(len(dataTypes))
trainSet = 1
testSet = 3

for i in range(len(dataTypes)):
    dataType = dataTypes[i]

    # Load data
    path = os.path.join("..", "data", dataType)
    data = utils.loadmat(path)
    print("+++ Loading dataset: {} ({} images)".format(dataType, data["x"].shape[2]))

    # Organize into numImages x numChannels x width x height
    x = data["x"].transpose([2, 0, 1])
    x = np.reshape(x, [x.shape[0], 1, x.shape[1], x.shape[2]])
    y = data["y"]
    # Convert data into torch tensors
    x = torch.tensor(x).float()
    y = torch.tensor(y).long()  # Labels are categorical

    # Define the model (implement this)
    model = CNN()
    model.train()
    # print(model)

    # / Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()  # includes softmax internally
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Start training
    xTrain = x[data["set"] == trainSet, :, :, :]
    yTrain = y[data["set"] == trainSet]

    # Loop over training data in some batches
    numTrain = xTrain.shape[0]
    numIters = 1000  # Do not adjust this
    batchSize = 32  # Do not adjust this

    # /Training loop: sample random mini-batches each iteration
    for it in range(numIters):
        # Sample a random mini-batch
        idx = torch.randint(0, numTrain, (batchSize,))
        xBatch = xTrain[idx]
        yBatch = yTrain[idx]

        # Forward pass
        outputs = model(xBatch)
        loss = criterion(outputs, yBatch)

        # Backward pass and parameter update
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Test model
    xTest = x[data["set"] == testSet, :, :, :]
    yTest = y[data["set"] == testSet]
    yPred = np.zeros(yTest.shape[0])

    # / Switch to eval mode: freezes BatchNorm running stats and disables dropout
    model.eval()
    with torch.no_grad():
        outputs = model(xTest)
        _, predicted = torch.max(outputs, dim=1)  # class with highest logit
        yPred = predicted.numpy()

    # Convert back to numpy arrays
    yTest = yTest.numpy()

    # pdb.set_trace()
    (acc, conf) = utils.evaluateLabels(yTest, yPred, False)
    print("Accuracy [testSet={}] {:.2f} %\n".format(testSet, acc * 100))
    accuracy[i] = acc

# Print the results in a table
print("+++ Accuracy Table [trainSet={}, testSet={}]".format(trainSet, testSet))
print("--------------------------------------------------")
print("dataset\t\t\t", end="")
print("{}\t".format("cnn"), end="")
print()
print("--------------------------------------------------")
for i in range(len(dataTypes)):
    print("{}\t".format(dataTypes[i]), end="")
    print("{:.2f}\t".format(accuracy[i] * 100))

# Once you have optimized the hyperparameters, you can report test accuracy
# by setting testSet=3. Do not optimize your hyperparameters on the
# test set. That would be cheating.
