import copy

from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import evaluate, get_model_size, get_model_perplexity_and_size, MiB
import awq
import linear_quantization

if __name__ == "__main__":
    #######################
    # Set the config here #
    #######################
    model_path = "facebook/opt-1.3b"
    # set group_size to the same group size as later quantizations
    group_size = 128

    # change use_fast to False if the check_fast_correct returns False
    # use_fast = check_fast_correct(model_path)
    # https://github.com/huggingface/transformers/pull/23789/changes
    # ^ using fast is fixed for OPT model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")

    # preserve baseline snapshot
    baseline_model = copy.deepcopy(model)
    def recover_model(): return model.load_state_dict(baseline_model.state_dict())

    # Evaluate the original model
    model_perplexity = evaluate(model, tokenizer)
    print(model.device)
    model_size = get_model_size(model, data_width=32, group_size=group_size)
    print(f"\nmodel perplexity: {model_perplexity:.2f}")
    print(f"model size: {model_size/MiB:.2f} MiB")

    # Linear Quantized
    bitwidth = 4
    linear_quantization.linear_pseudo_quantize_model(
        model, bitwidth, ("lm_head",))
    model_perplexity, model_size = get_model_perplexity_and_size(
        model, tokenizer, bitwidth, group_size)
    print(f"\nmodel perplexity: {model_perplexity:.2f}")
    print(f"model size: {model_size/MiB:.2f} MiB")

    # AWQ quantized
    recover_model()
    bitwidth = 4
    input_feat = awq.get_calib_feat(model, tokenizer)
    awq.pseudo_quantize_model_weight_auto_scale(
        model, w_bit=bitwidth, q_group_size=group_size, input_feat=input_feat)
    model_perplexity, model_size = get_model_perplexity_and_size(
        model, tokenizer, bitwidth, group_size)
    print(f"\nmodel perplexity: {model_perplexity:.2f}")
    print(f"model size: {model_size/MiB:.2f} MiB")
