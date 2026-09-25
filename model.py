"""Load the Qwen backbone and attach a two-class JEV head.

The language-model head stays on disk and is never loaded.
Only the new score layer is trained, then saved on its own.
"""

# Build the artifacts path from this file's location.
from pathlib import Path

# Hub id of the small Qwen checkpoint this tutorial builds on.
# The first run downloads it. Later runs reuse the Hugging Face cache.
MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Put your own Hugging Face cache folder here, or leave this as None.
# None uses the standard cache on whatever machine runs the scripts.
CACHE_DIR = None

# Tensors for the score layer, the pooling index, and the saved head.
import torch
# Base class for the wrapper around the frozen backbone and the new head.
from torch import nn
# Load the cached config, tokenizer, and Qwen2 stack without its language-model head.
from transformers import AutoConfig, AutoModel, AutoTokenizer

# Class 0 means the function name agrees with its body.
# Class 1 means the name and the body disagree.
LABELS = ("match", "mismatch")

# Function snippets in this tutorial are far shorter than the model context.
# Truncation at this length keeps the batches small and the last token meaningful.
MAX_LENGTH = 192

# Directory that holds the trained score layer, next to these scripts.
# The path is anchored to this file so the working directory does not matter.
ROOT = Path(__file__).resolve().parent

# File that stores only the classification head, not the 1.5B backbone.
# Training writes it and the checker reads it.
HEAD_PATH = ROOT / "artifacts" / "jev_head.pt"


# Extra loader arguments. CACHE_DIR is included only when a reader set one.
def hub_kwargs():
    # Start empty so an unset cache folder stays on the default Hugging Face cache.
    kwargs = {}
    # A reader who stores weights in a chosen folder assigns that folder to CACHE_DIR.
    if CACHE_DIR:
        # Pass that folder through. None and an empty string leave the default cache alone.
        kwargs["cache_dir"] = CACHE_DIR
    # Hand the arguments to every from_pretrained call in this file.
    return kwargs


# Load and configure the tokenizer paired with the cached Coder checkpoint.
def load_tokenizer():
    # Download the tokenizer on first use, or read it from CACHE_DIR when that is set.
    tokenizer = AutoTokenizer.from_pretrained(
        # The same Hub id used for the backbone, so the vocab stays paired with it.
        MODEL_ID,
        # Cache folder only when CACHE_DIR names one. Otherwise the default cache is used.
        **hub_kwargs(),
        # Close the load. The cache folder is included only when CACHE_DIR is set.
    )
    # Pooling uses the last real token, which is only well-defined with right padding.
    # Qwen generation often pads on the left, so the classification path overrides that.
    tokenizer.padding_side = "right"
    # A pad id is required once a batch mixes functions of different lengths.
    # This checkpoint already defines one; the assignment covers a missing pad id.
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    # Hand the configured tokenizer back to training and to the file checker.
    return tokenizer


# Load the transformer stack in the requested dtype and leave lm_head unread.
def load_backbone(dtype):
    # Read the config before any layer is constructed so one field can be cleared first.
    # A missing file is downloaded. A file already in the cache is reused.
    config = AutoConfig.from_pretrained(
        # Same Hub id as the weights.
        MODEL_ID,
        # Same optional cache folder as the tokenizer load.
        **hub_kwargs(),
        # Close the load. The cache folder is included only when CACHE_DIR is set.
    )
    # The checkpoint stores a window width even though sliding-window attention is off.
    # Clearing it keeps full attention on short functions and skips a startup warning.
    config.sliding_window = None
    # AutoModel builds Qwen2Model, the stack of transformer blocks, and skips lm_head.
    # The checkpoint still stores the word-guessing head; those tensors are unused here.
    backbone = AutoModel.from_pretrained(
        # Identify the Coder checkpoint by its Hub id.
        MODEL_ID,
        # bf16 on GPU keeps the frozen 1.5B stack near 3GB.
        # The caller passes float32 when the run is on CPU.
        torch_dtype=dtype,
        # Use the edited config so layers are built without the window warning.
        config=config,
        # Same optional cache folder as the config load.
        **hub_kwargs(),
        # Close the load. The cache folder is included only when CACHE_DIR is set.
    )
    # The backbone is a feature extractor for the new head, so it must not train.
    # Dropout is already zero in this config; eval mode keeps it that way.
    backbone.eval()
    # Return the frozen language stack to the wrapper that owns the score layer.
    return backbone


# Frozen Qwen stack plus a linear head that scores match against mismatch.
class JevModel(nn.Module):
    # Wrap the frozen Qwen stack and a freshly created linear classification head.
    def __init__(self, backbone):
        # Register this wrapper as a normal PyTorch module before attaching submodules.
        super().__init__()
        # Keep the transformer stack as a child module so device moves include it.
        self.backbone = backbone
        # Stop autograd from storing a backward graph through 28 transformer layers.
        # The head still receives a detached vector and can train on its own.
        for parameter in self.backbone.parameters():
            # Each backbone tensor is frozen, including norms and attention projections.
            parameter.requires_grad = False
        # The score layer maps the last-token vector onto match and mismatch.
        # Its width is the backbone hidden size, 1536 for this 1.5B checkpoint.
        self.score = nn.Linear(backbone.config.hidden_size, len(LABELS))

    # Pool the last real token and project it to two class logits.
    def forward(self, input_ids, attention_mask):
        # Stay in eval so a later module.train() call cannot turn backbone dropout on.
        # This config has zero dropout, and eval mode keeps the extractor stable.
        self.backbone.eval()
        # Run the frozen stack without building a backward graph.
        # The score layer below is outside this block, so its weights still receive gradients.
        with torch.no_grad():
            # One forward pass over the whole function. No tokens are generated.
            outputs = self.backbone(
                # Token ids for one padded batch of function source.
                input_ids=input_ids,
                # Mask that marks real tokens as 1 and right-padding as 0.
                attention_mask=attention_mask,
                # Classification does not need the key-value cache used by generation.
                use_cache=False,
                # Ask for an object with last_hidden_state rather than a plain tuple.
                return_dict=True,
                # Close the backbone call. The returned object holds last_hidden_state.
            )
            # Take the hidden states at every token, shape (batch, sequence, hidden).
            hidden = outputs.last_hidden_state
            # The causal model has mixed the entire function into the last real token.
            # With right padding, that index is one less than the count of mask ones.
            positions = attention_mask.sum(dim=1) - 1
            # Guard an empty mask so the index stays inside the sequence.
            positions = positions.clamp(min=0).long()
            # Build a row index so each example gathers its own last real token.
            rows = torch.arange(hidden.size(0), device=hidden.device)
            # Gather one vector per function. This is the input to the new head.
            pooled = hidden[rows, positions]
        # Cast to float32 so the small head trains in a stable dtype.
        # The backbone may be bf16; the cast detaches nothing extra beyond the no_grad block.
        pooled = pooled.float()
        # Project the pooled vector to two logits: match, then mismatch.
        return self.score(pooled)


# Assemble a tokenizer and a head-equipped model on the requested device.
def build_jev(device):
    # GPU runs the frozen stack in bf16. CPU runs it in float32.
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    # Load the paired tokenizer from the same cached checkpoint.
    tokenizer = load_tokenizer()
    # Load the transformer stack without the language-model head.
    backbone = load_backbone(dtype)
    # Attach a new, randomly initialized score layer on that stack.
    model = JevModel(backbone)
    # Move both the frozen stack and the score layer onto the chosen device.
    # Dtypes stay as they were: bf16 backbone, float32 score.
    model.to(device)
    # Return the pair every script needs for a forward pass.
    return tokenizer, model


# Tokenize function strings the same way during training and checking.
def encode(tokenizer, texts, device):
    # Turn function source strings into a right-padded batch of token ids.
    # Truncation applies the shared MAX_LENGTH cap used by training and checking.
    encoded = tokenizer(
        # One string per function, already stripped of surrounding blank lines.
        texts,
        # Pad this batch to its longest function so the tensors are rectangular.
        padding=True,
        # Cut any outlier that exceeds the tutorial's fixed context.
        truncation=True,
        # Shared cap so train and check tokenize a function the same way.
        max_length=MAX_LENGTH,
        # Ask the tokenizer for PyTorch tensors rather than Python lists.
        return_tensors="pt",
        # Close the tokenizer call. The dict holds input_ids and attention_mask.
    )
    # Move token ids onto the same device as the backbone.
    input_ids = encoded["input_ids"].to(device)
    # Move the padding mask with them. Pooling reads this mask.
    attention_mask = encoded["attention_mask"].to(device)
    # Hand back the two tensors the forward pass requires.
    return input_ids, attention_mask


# Score each function string and return its label with a confidence.
def predict(model, tokenizer, texts):
    # An empty file has no functions, so skip the model and return no rows.
    if not texts:
        # The caller prints a header and exits cleanly on this empty list.
        return []
    # Read the device from the score layer, which train and check both place explicitly.
    device = model.score.weight.device
    # Collect (label, confidence) in the same order as the input strings.
    results = []
    # Score a handful of functions at a time so a long module does not become one giant batch.
    step = 8
    # Inference never needs gradients, including through the score layer.
    with torch.no_grad():
        # Walk the texts in fixed-size windows.
        for start in range(0, len(texts), step):
            # Slice the next window of function source strings.
            chunk = texts[start:start + step]
            # Tokenize that window on the model device.
            input_ids, attention_mask = encode(tokenizer, chunk, device)
            # Logits has one row per function and one column per label.
            logits = model(input_ids, attention_mask)
            # Convert logits to probabilities that sum to 1 across the two labels.
            probabilities = torch.softmax(logits, dim=-1)
            # Confidence is the probability of the chosen label, not a calibrated percentage.
            confidence, index = probabilities.max(dim=-1)
            # Pair each chosen class id with its probability.
            for label_index, score in zip(index.tolist(), confidence.tolist()):
                # Store the string label from LABELS so callers do not handle raw ids.
                results.append((LABELS[label_index], score))
    # Return one result per input function, in order.
    return results


# Write the score-layer tensors to disk without copying the backbone.
def save_head(model, path):
    # Create the artifacts directory the first time a head is saved.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Persist only the linear layer. The backbone remains in the Hub cache.
    torch.save(model.score.state_dict(), path)


# Copy a trained score layer into a freshly built model.
def load_head(model, path):
    # Refuse a check run that has not trained a head yet.
    if not path.is_file():
        # Tell the reader the one command that produces the missing file.
        raise SystemExit(f"Missing {path}. Train it with: python train.py")
    # Load the tensor dict onto the device where the fresh score layer already sits.
    state = torch.load(path, map_location=model.score.weight.device, weights_only=True)
    # Copy the trained weights into the newly attached head.
    model.score.load_state_dict(state)
    # Return the same module so the caller can run it immediately.
    return model
