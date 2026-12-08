import torch


def _use_eos_as_pad(tokenizer):
    """gpt2, used by the example configs, has no pad token.

    ``padding="max_length"`` raises if ``pad_token`` is missing. The eos id is
    a valid pad id, and the label mask already excludes those positions.
    """
    if getattr(tokenizer, "pad_token_id", None) is not None:
        return
    eos_token = getattr(tokenizer, "eos_token", None)
    if eos_token is None:
        return
    tokenizer.pad_token = eos_token
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = getattr(tokenizer, "eos_token_id", None)


def process_sft(examples, tokenizer, trainer_sequence_length):
    """
    Process examples for supervised fine-tuning by:
    1. Tokenizing prompts and completions separately
    2. Combining them into full examples with EOS token
    3. Creating position_ids for each token in the sequence
    4. Creating label_mask that only enables loss on completion tokens

    Args:
        examples: Dictionary with 'prompt' and 'completion' fields
        tokenizer: HuggingFace tokenizer
        trainer_sequence_length: Maximum sequence length for training

    Returns:
        Dictionary with processed tokens including:
        - input_ids: Combined tokenized sequence
        - position_ids: Sequential position IDs for each token
        - label_mask: Boolean mask with True only for completion tokens
        - attention_mask: Attention mask for padding
        - label_ids: Same as input_ids, used for loss calculation
    """
    # First tokenize prompts and completions separately to get lengths
    tokenizer(examples["prompt"], padding=False, truncation=False, return_tensors=None)

    tokenizer(examples["completion"], padding=False, truncation=False, return_tensors=None)

    # Combine prompt and completion with EOS token
    texts = [
        f"{prompt}{completion}{tokenizer.eos_token}"
        for prompt, completion in zip(examples["prompt"], examples["completion"])
    ]

    # Use trainer_sequence_length + 1 to match collator's expectation
    max_length = trainer_sequence_length + 1

    # Pad on the right. Qwen2 builds cu_seqlens from positions equal to 0, so a
    # left-padded row does not start a sequence at index 0 and those pad tokens
    # never enter flash attention. The label mask would then multiply a hole.
    _use_eos_as_pad(tokenizer)
    previous_side = getattr(tokenizer, "padding_side", None)
    if previous_side is not None:
        tokenizer.padding_side = "right"
    try:
        # Tokenize combined text. Pad every row to sequence_length + 1 so the
        # collator can stack a batch even when the longest row is shorter.
        tokenized = tokenizer(
            texts, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt"
        )
    finally:
        if previous_side is not None:
            tokenizer.padding_side = previous_side

    # Get filtered prompt tokens for length calculation
    filtered_prompt_tokens = tokenizer(examples["prompt"], padding=False, truncation=False, return_tensors=None)

    # Get attention mask and convert to bool
    attention_mask = tokenized["attention_mask"].bool()
    batch_size, seq_length = attention_mask.shape

    # Create sequential position_ids initialized to -1 (for padding)
    position_ids = torch.full((batch_size, seq_length), fill_value=-1, dtype=torch.long)

    # Create label_mask (initialize to False)
    label_mask = torch.zeros((batch_size, seq_length), dtype=torch.bool)

    # For each sequence in the batch
    for i in range(batch_size):
        # Real tokens may sit at either end, depending on padding_side.
        valid_idx = torch.where(attention_mask[i])[0]
        valid_length = int(valid_idx.numel())
        if valid_length == 0:
            continue
        position_ids[i, valid_idx] = torch.arange(valid_length)

        prompt_length = min(len(filtered_prompt_tokens["input_ids"][i]), valid_length)
        # If the prompt consumes every real token, no token contributes to the loss.
        if prompt_length < valid_length:
            label_mask[i, valid_idx[prompt_length:]] = True

    # Create label_ids (same as input_ids)
    tokenized["label_ids"] = tokenized["input_ids"].clone()

    # Add the created tensors
    tokenized["position_ids"] = position_ids
    tokenized["label_mask"] = label_mask

    # Keep attention_mask for model's use
    tokenized["attention_mask"] = attention_mask

    # Log examples where prompt consumes all tokens
    too_long_prompts = sum(1 for i in range(batch_size) if not label_mask[i].any())
    if too_long_prompts > 0:
        print(
            f"Warning: {too_long_prompts}/{batch_size} examples have prompts that are too long, no completion tokens"
        )

    return tokenized


def prepare_sft_dataset(raw_dataset, tokenizer, trainer_sequence_length, debug_max_samples=None, num_proc=1):
    """
    Prepare a dataset for supervised fine-tuning by processing the examples
    and filtering invalid samples.

    Args:
        raw_dataset: Dataset containing 'prompt' and 'completion' fields
        tokenizer: HuggingFace tokenizer
        trainer_sequence_length: Maximum sequence length for training
        debug_max_samples: If set, limit the dataset to this many samples
        num_proc: Number of processes for parallelization

    Returns:
        Processed dataset ready for training
    """
    # If in debug mode, limit the dataset size before processing
    if debug_max_samples is not None:
        print(f"DEBUG MODE: Limiting dataset to {debug_max_samples} samples")
        raw_dataset = raw_dataset.select(range(min(debug_max_samples, len(raw_dataset))))

    # Create a wrapper function that handles empty examples correctly
    def process_fn(examples):
        # Check if there are any examples to process
        if len(examples["prompt"]) == 0:
            return {k: [] for k in ["input_ids", "position_ids", "label_ids", "label_mask", "attention_mask"]}

        # Process the examples
        result = process_sft(examples, tokenizer, trainer_sequence_length)
        return result

    # Apply the map function to process the dataset
    train_dataset = raw_dataset.map(
        process_fn, batched=True, remove_columns=raw_dataset.column_names, num_proc=num_proc
    )

    # Filter out examples where:
    # 1. All position_ids are -1 (completely padding)
    # 2. All label_mask values are False (no tokens contribute to loss)
    def is_valid_sample(example):
        # Check if there's at least one non-padding token
        has_content = any(pos_id >= 0 for pos_id in example["position_ids"])

        # Check if there's at least one token that contributes to loss
        has_label = any(mask for mask in example["label_mask"])

        # Sample is valid if it has content AND at least one token for loss
        return has_content and has_label

    # Apply the filter
    original_size = len(train_dataset)
    train_dataset = train_dataset.filter(is_valid_sample)
    filtered_size = len(train_dataset)

    # Log how many samples were filtered out
    if original_size > filtered_size:
        print(
            f"Filtered out {original_size - filtered_size} samples ({(original_size - filtered_size) / original_size:.2%}) with no valid tokens for loss calculation"
        )

    return train_dataset


# Optional: Additional functions for sequence packing can be added here
def pack_sft_sequences(tokenized_examples, max_length, tokenizer):
    """
    Pack multiple SFT examples into a single sequence to improve training efficiency.
    This is a placeholder for future implementation.

    Args:
        tokenized_examples: List of tokenized examples
        max_length: Maximum sequence length
        tokenizer: HuggingFace tokenizer

    Returns:
        Packed sequences with appropriate position_ids and label_masks
    """
    # TODO: Implement sequence packing for SFT
    # This function would concatenate multiple examples into a single sequence
    # while maintaining proper position_ids and label_masks
    raise NotImplementedError("Sequence packing for SFT is not yet implemented")
