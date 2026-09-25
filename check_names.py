"""Flag functions whose names disagree with their bodies.

Reads a Python file, scores each top-level function with the trained
JEV head, and exits non-zero when any name is a mismatch.
"""

# Parse function definitions without executing the file under test.
import ast
# Accept an optional path to the module that should be scanned.
import argparse
# Return a status code a shell alias or a git hook can act on.
import sys
# Turn the command-line path into a file path.
from pathlib import Path

# Select the device the frozen backbone will run on.
import torch

# Build the cached Qwen stack, load the trained head, and score source text.
from model import HEAD_PATH, build_jev, load_head, predict


# Pull top-level functions out of a Python file as (name, source) pairs.
def extract_functions(path):
    # Read the module as text. This tool never imports or runs it.
    source = path.read_text(encoding="utf-8")
    # Parse with the standard library. A syntax error is reported below.
    try:
        # Build an AST so the split follows Python grammar.
        tree = ast.parse(source)
    # Stop on invalid Python before loading the 1.5B backbone.
    except SyntaxError as exc:
        # Include the path and the parser's own message.
        raise SystemExit(f"{path} is not valid Python: {exc}")
    # Collect functions in the order they appear in the file.
    found = []
    # Walk only the module body, so nested defs and methods stay out of the demo.
    for node in tree.body:
        # Accept both ordinary and async functions at module scope.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Slice the same kind of source string the training CSV stores.
            segment = ast.get_source_segment(source, node)
            # Ignore a node that cannot be mapped back onto the file text.
            if segment:
                # Keep the defined name beside the stripped source.
                found.append((node.name, segment.strip()))
    # Hand the ordered pairs to the scoring loop.
    return found


# Scan one file, print a verdict per function, and exit 1 if any mismatch is found.
def main():
    # Describe the one-file checker used for the VS Code demonstration.
    parser = argparse.ArgumentParser(description="Flag function names that disagree with their bodies.")
    # Default to the demo module so a bare `python check_names.py` scans it.
    parser.add_argument("path", nargs="?", default=str(HEAD_PATH.parents[1] / "sample_module.py"))
    # Read the optional path from the command line.
    args = parser.parse_args()
    # Resolve whatever path the user passed.
    path = Path(args.path)
    # Refuse a missing file before the model is loaded.
    if not path.is_file():
        # Name the path that could not be opened.
        raise SystemExit(f"No such file: {path}")
    # Split the module into function names and their source text.
    functions = extract_functions(path)
    # Use the GPU when it is visible, otherwise the CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load the cached backbone and attach a fresh, untrained score layer.
    tokenizer, model = build_jev(device)
    # Overwrite that fresh layer with the weights written by train.py.
    load_head(model, HEAD_PATH)
    # Inference only. The backbone is already held in eval inside forward.
    model.score.eval()
    # The model scores source text. Names are printed separately.
    texts = [text for _name, text in functions]
    # One (label, confidence) pair per function, in file order.
    judged = predict(model, tokenizer, texts)
    # Fixed columns so the terminal screenshot lines up with the editor.
    print(f"{'name':<18} {'verdict':<10} confidence")
    # Count disagreements. A non-zero count becomes the process exit code.
    flagged = 0
    # Pair each function name with the head's verdict.
    for (name, _text), (label, score) in zip(functions, judged):
        # Mark a mismatch so it is visible beside an IDE that stays silent on it.
        marker = "  FLAG" if label == "mismatch" else ""
        # Print the name, the label, and the probability of that label.
        print(f"{name:<18} {label:<10} {score:0.2f}{marker}")
        # A mismatch is the only outcome that should fail a hook.
        if label == "mismatch":
            # Count it toward the exit status.
            flagged += 1
    # Summarize the file in one line under the table.
    print(f"flagged {flagged} of {len(functions)}")
    # Exit 1 when the head found at least one dishonest name.
    sys.exit(1 if flagged else 0)


# Run the scanner when this file is the program being executed.
if __name__ == "__main__":
    # Delegate to main so the exit status comes from sys.exit there.
    main()
