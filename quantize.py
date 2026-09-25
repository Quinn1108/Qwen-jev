"""Shrink the frozen Qwen backbone with dynamic int8 quantization.

Training and name checking keep the ordinary backbone so their results stay stable.
Run this after train.py when you want a smaller copy of that backbone in memory.
Dynamic quantization here is a CPU step. It packs the large linear layers as int8.
"""

# Integer type used for the packed linear weights.
import torch
# The layers this script compresses are ordinary linear maps.
from torch import nn

# Same backbone loader the rest of the project uses, without a private cache path.
from model import HEAD_PATH, LABELS, build_jev, load_head


# Count the bytes currently stored in a module's parameters and buffers.
def nbytes(module):
    # Start from zero and add each tensor's storage.
    total = 0
    # Parameters are the learned weights, including the frozen backbone.
    for parameter in module.parameters():
        # element_size is the bytes in one number, so int8 counts as one byte.
        total += parameter.numel() * parameter.element_size()
    # Buffers hold scales and other tensors that are not trained with Adam.
    for buffer in module.buffers():
        # Add those bytes too, or the int8 scales would be left out of the after size.
        total += buffer.numel() * buffer.element_size()
    # Return the running total in bytes.
    return total


# Load the backbone, pack its linear layers, and print the size change.
def main():
    # Quantized linear layers in this script run on CPU.
    device = torch.device("cpu")
    # Load Qwen the same way as training. The word-guessing head is still left behind.
    tokenizer, model = build_jev(device)
    # Put the trained classification head back on, if train.py has saved one.
    load_head(model, HEAD_PATH)
    # The backbone must be float32 before dynamic quantization will accept it.
    model.backbone.float()
    # Bytes of the ordinary float32 backbone, before any packing.
    before = nbytes(model.backbone)
    # Pack every linear layer to int8. The backbone stays frozen. No labels are needed.
    model.backbone = torch.quantization.quantize_dynamic(
        # The module whose linear maps will be packed.
        model.backbone,
        # Only linear layers. Norms and the small score head stay as they are.
        {nn.Linear},
        # One byte per weight, plus a small scale, instead of four bytes per weight.
        dtype=torch.qint8,
        # Close the packing call. The result replaces the ordinary backbone.
    )
    # Bytes after packing, including the new scale buffers.
    after = nbytes(model.backbone)
    # Show the shrink in gigabytes so the photograph analogy has a number.
    print(f"backbone before {before / 1e9:.2f} GB")
    # The second line is the compressed size.
    print(f"backbone after  {after / 1e9:.2f} GB")
    # One short forward pass proves the packed backbone still feeds the trained head.
    encoded = tokenizer("def add(a, b):\n    return a * b", return_tensors="pt")
    # Score that function. The head itself is not quantized.
    scores = model(encoded["input_ids"], encoded["attention_mask"])
    # Turn the two raw scores into probabilities so the printed label is readable.
    probabilities = torch.softmax(scores, dim=-1)
    # The chosen label is the larger of the two probabilities.
    confidence, index = probabilities.max(dim=-1)
    # Name that label from the shared match / mismatch list.
    label = LABELS[index.item()]
    # Show that a known mismatch is still recognized after packing.
    print(f"{label} {confidence.item():.2f}")


# Run the compression when this file is the program being executed.
if __name__ == "__main__":
    # Delegate to main so the printed sizes come from one place.
    main()
