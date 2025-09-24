from datasets import load_dataset

# 1. Load the ~10 BT sample
from datasets import load_dataset

# Test WikiText dataset loading
ds = load_dataset("wikitext", "wikitext-103-v1", split="train")
ds_slice = ds.select(range(10, 21))  # Test samples 10-20

# 2. Select examples 10 through 20 (inclusive)
ds_slice = ds.select(range(10, 21))

# 3. Define your separator
separator = "-" * 46  # yields "----------------------------------------------"

# 4. Open an output file and write each example’s full text + separator
output_path = "sample-10BT-first10-20.txt"
with open(output_path, "w", encoding="utf-8") as f:
    for idx, example in enumerate(ds_slice, start=1):
        # write the text
        f.write(example["text"].strip() + "\n")
        # write the separator
        f.write(separator + "\n\n")
        # mirror to console
        print(separator)
        print(f"Wrote example {idx}")

print(f"\nAll {len(ds_slice)} examples written to {output_path}")
