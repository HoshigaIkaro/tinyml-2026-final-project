import copy

from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import evaluate, get_model_size, MiB

#########################
# Choose the model here #
#########################
model_path = "facebook/opt-1.3b"
group_size = 128

# change use_fast to False if the check_fast_correct returns False
# use_fast = check_fast_correct(model_path)
# print(use_fast)
# tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=use_fast)

# auto choose tokenizer
# https://github.com/huggingface/transformers/pull/23789/changes
# ^ using fast is fixed for OPT model
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")

# preserve baseline snapshot
baseline_model = copy.deepcopy(model)
recover_model = lambda: model.load_state_dict(baseline_model.state_dict())


if __name__ == "__main__":
    # Evaluate the model
    model_perplexity = evaluate(model, tokenizer)
    print(model.device)
    # set group_size to the same group size as later quantizations
    model_size = get_model_size(model, data_width=32, group_size=group_size)
    print(f"\nmodel perplexity: {model_perplexity:.2f}")
    print(f"model size: {model_size/MiB:.2f} MiB")

