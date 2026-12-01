import copy

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import smoothquant
from utils import evaluate, get_model_size, get_model_perplexity_and_size, MiB
import awq
import linear_quantization
import gc

import utils

MODELS = [
    "facebook/opt-1.3b",
    "facebook/opt-2.7b"
]

if __name__ == "__main__":
    #######################
    # Set the config here #
    #######################
    model_path = "facebook/opt-1.3b"
    awq_group_size = 128

    print(f"Model: {model_path}")

    # change use_fast to False if the check_fast_correct returns False
    # use_fast = check_fast_correct(model_path)
    # https://github.com/huggingface/transformers/pull/23789/changes
    # ^ using fast is fixed for OPT model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")

    # preserve baseline snapshot
    # baseline_sd = {k: v.detach().cpu().clone()
    #                for k, v in model.state_dict().items()}
    # def recover_model(): model.load_state_dict(baseline_sd)
    # baseline_model = copy.deepcopy(model)
    # def recover_model(): return model.load_state_dict(baseline_model.state_dict())
    def recover_model(): 
        gc.collect()
        torch.cuda.empty_cache()
        return AutoModelForCausalLM.from_pretrained(
        model_path, device_map="auto")
    # Evaluate the original model
    print(model.device)

    # print("Original Model")
    # model_perplexity = evaluate(model, tokenizer)
    # model_size = get_model_size(
    #     model, data_width=32, group_size=-1)  # f32, no groups
    # print(f"\nmodel perplexity: {model_perplexity:.2f}")
    # print(f"model size: {model_size/MiB:.2f} MiB\n")
    # gc.collect()

    # # Linear Quantized
    # print("Linear Quantized Model")
    # bitwidth = 4
    # linear_quantization.linear_pseudo_quantize_model(
    #     model, bitwidth, [])
    # model_perplexity = evaluate(model, tokenizer)
    # model_size = get_model_size(
    #     model, data_width=bitwidth, group_size=-1)  # no groups
    # print(f"\nmodel perplexity: {model_perplexity:.2f}")
    # print(f"model size: {model_size/MiB:.2f} MiB\n")
    # gc.collect()

    # # AWQ quantized round no auto scale for decoder layers
    # model = recover_model()
    # print("AWQ Quantized Model")
    # gc.collect()
    # bitwidth = 4
    # awq.pseudo_quantize_model_weight(
    #     model, w_bit=bitwidth, q_group_size=awq_group_size)
    # model_perplexity = evaluate(model, tokenizer)
    # model_size = get_model_size(
    #     model, data_width=bitwidth, group_size=awq_group_size)
    # print(f"\nmodel perplexity: {model_perplexity:.2f}")
    # print(f"model size: {model_size/MiB:.2f} MiB\n")

    # # AWQ quantized auto scale
    # model = recover_model()
    # print("AWQ Quantized Model with Auto Scale")
    # gc.collect()
    # bitwidth = 4
    # input_feat = utils.get_calib_feat_mean(model, tokenizer)
    # awq.pseudo_quantize_model_weight_auto_scale(
    #     model, w_bit=bitwidth, q_group_size=awq_group_size, input_feat=input_feat)
    # model_perplexity = evaluate(model, tokenizer)
    # model_size = get_model_size(
    #     model, data_width=bitwidth, group_size=awq_group_size)
    # print(f"\nmodel perplexity: {model_perplexity:.2f}")
    # print(f"model size: {model_size/MiB:.2f} MiB\n")

    # SmoothQuant
    model = recover_model()
    print("SmoothQuantized Model")
    gc.collect()
    bitwidth = 4
    input_feat = utils.get_calib_feat_mean(model, tokenizer)
    smoothquant.smooth_and_pseudo_quantize(
        model, w_bit=bitwidth, q_group_size=awq_group_size, migration_strength=torch.Tensor([0.5]).to(device=model.device), input_feat=input_feat)
    model_perplexity = evaluate(model, tokenizer)
    model_size = get_model_size(
        model, data_width=bitwidth, group_size=awq_group_size)
    print(f"\nmodel perplexity: {model_perplexity:.2f}")
    print(f"model size: {model_size/MiB:.2f} MiB\n")
