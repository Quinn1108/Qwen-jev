"""Train only the JEV classification head on data/names.csv.

The Qwen backbone stays frozen. Each row is a function whose name
either agrees with its body (match) or contradicts it (mismatch).
"""

# Command-line flags for epochs, learning rate, batch size, and the CSV path.
import argparse
# Read labeled function text, including newlines inside quoted fields.
import csv
# Shuffle row indexes with a private generator so each epoch is reproducible.
import random
# Turn a relative or absolute --data string into a filesystem path.
from pathlib import Path

# Choose CUDA or CPU and build the integer class-id tensor for each batch.
import torch
# Cross-entropy over the two score-layer logits.
from torch import nn

# Shared loader, tokenizer, frozen-backbone model, and head file path.
from model import HEAD_PATH, LABELS, build_jev, encode, predict, save_head

# Default table of function snippets and their match or mismatch labels.
# Resolved from this script's location via the head path's parent directories.
DEFAULT_DATA = HEAD_PATH.parents[1] / "data" / "names.csv"


# Load the CSV into (function source, label) pairs.
def read_rows(path):
    # Open the CSV as UTF-8 and keep embedded newlines inside quoted function text.
    with path.open(newline="", encoding="utf-8") as handle:
        # Expect a header row with the columns text and label.
        reader = csv.DictReader(handle)
        # Accumulate (source, label) pairs in file order.
        rows = []
        # One CSV record is one labeled function.
        for record in reader:
            # Strip surrounding whitespace so training text matches the checker's slices.
            text = record["text"].strip()
            # Labels in the file are the strings match and mismatch.
            label = record["label"].strip()
            # Reject a typo early, before a long backbone run.
            if label not in LABELS:
                # Name the bad value so the CSV can be corrected.
                raise SystemExit(f"Unknown label {label!r} in {path}")
            # Keep the cleaned pair for batching.
            rows.append((text, label))
    # Hand the full table back to the training loop.
    return rows


# Yield shuffled mini-batches of function text and integer class ids.
def epoch_batches(rows, batch_size, seed):
    # Copy the row indexes so shuffling does not reorder the caller's list.
    order = list(range(len(rows)))
    # Shuffle with a local generator so the global RNG stays untouched.
    random.Random(seed).shuffle(order)
    # Yield successive slices of the shuffled order.
    for start in range(0, len(order), batch_size):
        # The last slice is shorter when the row count is not divisible by the batch size.
        indexes = order[start:start + batch_size]
        # Materialize the functions and integer class ids for this step.
        texts = []
        # Class ids sit in a plain list until they become a tensor.
        labels = []
        # Walk the shuffled indexes for this batch.
        for index in indexes:
            # Split the stored pair into source text and string label.
            text, label = rows[index]
            # The batch tokenizer accepts a list of source strings.
            texts.append(text)
            # Map the string label onto the column order of the score layer.
            labels.append(LABELS.index(label))
        # Give the step its texts and its class ids.
        yield texts, labels


# Fraction of CSV rows whose predicted label matches the gold label.
def accuracy(model, tokenizer, rows):
    # Separate the columns predict() and the label list expect.
    texts = [text for text, _label in rows]
    # Run the same inference path the file checker uses.
    guessed = predict(model, tokenizer, texts)
    # Count rows whose predicted label string equals the CSV label.
    correct = 0
    # Zip predictions with the gold labels in row order.
    for (_text, gold), (label, _score) in zip(rows, guessed):
        # A hit is an exact label string match, match or mismatch.
        if label == gold:
            # Increment the running total of hits.
            correct += 1
    # Return the fraction correct. The caller prints it once per epoch.
    return correct / len(rows)


# Fit the score layer on the CSV while the Qwen stack stays frozen.
def train(rows, device, epochs, learning_rate, batch_size):
    # Fix initialization of the new head so a rerun starts from the same weights.
    torch.manual_seed(0)
    # Load the cached backbone, skip its language-model head, and attach a new score layer.
    tokenizer, model = build_jev(device)
    # Re-draw the score weights after loading, which itself touches the RNG.
    model.score.reset_parameters()
    # The linear layer is the only submodule allowed to leave train-time noise on.
    # The backbone is forced back to eval inside every forward pass.
    model.score.train()
    # Count tensors that will receive gradients, to show the freeze worked.
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    # Count every parameter, frozen backbone included.
    total = sum(parameter.numel() for parameter in model.parameters())
    # Print the comparison. The trainable count is the score matrix plus its bias.
    print(f"trainable parameters {trainable} / {total}")
    # Optimize only the score layer. Backbone tensors are absent from this list.
    optimizer = torch.optim.AdamW(model.score.parameters(), lr=learning_rate)
    # Standard classification loss over the two logits.
    criterion = nn.CrossEntropyLoss()
    # Repeat full passes over the CSV.
    for epoch in range(1, epochs + 1):
        # Accumulate the mean loss for the printed epoch line.
        total_loss = 0.0
        # Count optimizer steps so the mean is over batches, not rows.
        steps = 0
        # Shuffle differently each epoch while staying reproducible from the seed.
        for texts, label_ids in epoch_batches(rows, batch_size, seed=epoch):
            # Tokenize this batch on the training device.
            input_ids, attention_mask = encode(tokenizer, texts, device)
            # Forward through the frozen backbone and the live score layer.
            logits = model(input_ids, attention_mask)
            # Gold ids as a tensor on the same device as the logits.
            targets = torch.tensor(label_ids, device=device)
            # Compare predicted logits with the gold class ids.
            loss = criterion(logits, targets)
            # Drop leftover gradients from the previous score update.
            optimizer.zero_grad()
            # Backprop into the score layer only. The backbone ran under no_grad.
            loss.backward()
            # Apply the AdamW step to the score weight and bias.
            optimizer.step()
            # Add this batch's loss as a Python float so the graph can be freed.
            total_loss += loss.item()
            # Record that another batch finished.
            steps += 1
        # Measure the head against the same CSV it is fitting.
        score = accuracy(model, tokenizer, rows)
        # Show progress as epoch, mean batch loss, and training-set accuracy.
        print(f"epoch {epoch}  loss {total_loss / steps:.4f}  train_acc {score:.3f}")
    # Switch the head to inference mode before it is saved and returned.
    model.score.eval()
    # Hand back the fitted model and the tokenizer that matches it.
    return model, tokenizer


# Define the training command and its default hyperparameters.
def parse_args():
    # Build the command line for a tutorial run with sensible defaults.
    parser = argparse.ArgumentParser(description="Train the JEV head on labeled functions.")
    # CSV path, defaulting to data/names.csv beside this script.
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    # Twenty passes are enough for this table, including the min/max name swaps.
    parser.add_argument("--epochs", type=int, default=20)
    # A step size of 1e-3 fits the min/max swaps on this frozen backbone.
    parser.add_argument("--lr", type=float, default=1e-3)
    # Small batches are enough; each step still runs the full backbone forward.
    parser.add_argument("--batch-size", type=int, default=8)
    # Return the parsed namespace to main.
    return parser.parse_args()


# Train on the CSV and save the score layer to artifacts/jev_head.pt.
def main():
    # Read epochs, learning rate, batch size, and the CSV path.
    args = parse_args()
    # Absolute by default. A relative --data value is resolved from the working directory.
    data_path = Path(args.data)
    # Use the GPU when one is visible. The frozen stack is small enough for this card.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load every labeled function from the CSV.
    rows = read_rows(data_path)
    # Refuse an empty table rather than training a head on nothing.
    if not rows:
        # Point at the file that failed to yield rows.
        raise SystemExit(f"No rows in {data_path}")
    # Fit the score layer and keep the tokenizer that was paired with the backbone.
    model, _tokenizer = train(rows, device, args.epochs, args.lr, args.batch_size)
    # Write the score tensors to artifacts/jev_head.pt.
    save_head(model, HEAD_PATH)
    # Print the file the checker will load.
    print(f"saved {HEAD_PATH}")


# Start training when this file is executed as a script.
if __name__ == "__main__":
    # Run the training entry point when this file is the script.
    main()
