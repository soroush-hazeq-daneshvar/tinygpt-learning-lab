# Session 00 - Training Basics

**Level:** Beginner
**Goal:** Learn the vocabulary and loop used to train every neural network.

## Before Session 01

Training is a repeated optimization process:

1. Create a model.
2. Send a batch of inputs through the model.
3. Compare predictions with targets using a loss function.
4. Use `.backward()` to calculate gradients.
5. Use an optimizer to update parameters.
6. Clear gradients and repeat.
7. Check held-out validation data.

```
model.train()
for inputs, targets in batches:
    optimizer.zero_grad(set_to_none=True)
    predictions = model(inputs)
    loss = loss_function(predictions, targets)
    loss.backward()
    optimizer.step()
```

## Important Terms

| Term | Meaning |
|------|---------|
| Epoch | One pass through the complete training dataset |
| Batch | One subset of examples used in a parameter update |
| Iteration / step | One optimizer update |
| Learning rate | Size of each parameter update |
| Gradient | Direction and size of change indicated by the loss |
| Loss | A number measuring how wrong predictions are |
| Training split | Data used to update parameters |
| Validation split | Data used to measure generalization |

## Train vs Eval

Call `model.train()` before training. It enables layers such as dropout.
Call `model.eval()` during validation or generation. It disables training-only behavior and is normally combined with `torch.no_grad()`.

## Generalization

- Training loss should usually decrease.
- Validation loss is the more important check for unseen data.
- Falling training loss with rising validation loss can indicate overfitting.
- Too much loss on both splits can indicate underfitting.

## How to Use

```bash
cd sessions/00_training_basics
python main.py
```

The lesson trains a tiny linear model on a simple function and compares training and validation loss.

## Exercises

1. Change the learning rate from `0.05` to `0.5`. Observe stability.
2. Change the noise level in the target data.
3. Print the first few gradients before an optimizer step.
4. Set a second model to a single fixed parameter and compare its training and validation loss.

## Next

-> [Session 01 - Tensors & Autograd](../01_tensors_and_autograd/)
