# %% [markdown]
# # Homework 10
# 
# Pre-trained large language models (LLMs) compress knowledge from vast amounts of text, but in practice they often need additional fine-tuning to perform well on specific downstream tasks. Fine-tuning can be done by updating all of a model’s parameters (full-model fine-tuning) or by modifying only a small subset, a strategy known as parameter-efficient fine-tuning (PEFT), which is typically preferred for its computational and memory savings.
# 
# Low-Rank Adaptation (LoRA) is a popular option for PEFT, because it introduces small trainable matrices (A and B) that adjust a model’s generation without altering most existing parameters. In this homework, we will fine-tune a pretrained LLM, HuggingFace’s SmolLM2, on a downstream dataset using both full-model training and LoRA. After evaluating the full-model version in Part 1, we will implement our own LoRA-based fine-tuning in Part 3. For more background on LoRA, you may find it helpful to review the original paper: https://arxiv.org/pdf/2106.09685
# 
# 
# **!NOTE!**
# * Please run any training related code under the `__name__ == '__main__'` block. This prevents any time-out when running your solution on Markus. Basically, any code that is not a python function should go under the `__name__ == '__main__'` block.
# 
# **Version updated**: Nov 23rd, 2026.
# 

# %%
import torch
import numpy as np
import torch.nn as nn
from typing import List
from torch.utils.data import DataLoader

if __name__ == '__main__':

    # !pip install datasets # comment out when submitting
    # !pip install evaluate # comment out when submitting

    import os
    os.environ["USE_HUB_KERNELS"] = "0"  # Standard PyTorch kernels work on CPU and CUDA.
    import torch
    import random
    import evaluate
    import requests
    import numpy as np
    import pandas as pd
    import torch.nn as nn
    from io import BytesIO
    from typing import List

    from tqdm.auto import tqdm
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers import get_scheduler
    from datasets import load_dataset
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, login

# %%
if __name__ == '__main__':
    def in_colab():
        try:
            import google.colab
            return True
        except ImportError:
            return False

    if in_colab():
        from google.colab import drive
        drive.mount('/content/drive')
        MODEL_SAVE_PATH = '/content/drive/MyDrive'
    else:
        MODEL_SAVE_PATH = '.'

# %% [markdown]
# # Setting up
# 
# HuggingFace’s **SmolLM2-135M** is a pretrained language model with 135 million parameters, trained using a next-token prediction objective in which the model learns to generate the next tokens in a sequence given some input text.  However, as you will soon observe, the base model is not yet capable of producing clean, well-structured answers in response to user prompts.
# 
# To adapt the model to engage in multi-turn dialogue and better follow instructions, we will fine-tune it on a subset of **SmolTalk**, a synthetic dataset created specifically to improve the model's instruction following ability (fine-tuning an LLM on such dataset is often referred to as "instruction-tuning" in practice). SmolTalk is the same dataset used to produce SmolLM2’s Instruct variants, and our fine-tuning will demonstrate how instruction tuning improves conversational and response generation ability.
# 
# Finally, you will **upload your fine-tuned models to HuggingFace**. To do this, you should [sign up](https://huggingface.co/join) if you don't have an account already, and [set up an access token](https://huggingface.co/docs/hub/en/security-tokens). While this is not the only approach, one way you can easily push your trained model on Colab:
# 
# ```
# if __name__ == '__main__':
#     !huggingface-cli login # paste your token when prompted
#     your_finetuned_model.push_to_hub('your_username/model_repo_name_you_choose')
#     tokenizer.push_to_hub('your_username/model_repo_name_you_choose')
# ```

# %%
######################## DO NOT MODIFY ########################
# Download the model and tokenizer
if __name__ == '__main__':
    checkpoint = "HuggingFaceTB/SmolLM2-135M"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.pad_token = '<|pad_token|>'
    print(tokenizer.eos_token)
    print(tokenizer.bos_token)
    print(tokenizer.pad_token)

    model_full = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float32).to(device)
    print(model_full)

    inputs = tokenizer.encode("Gravity is", return_tensors="pt").to(device)
    outputs = model_full.generate(inputs)
    print(tokenizer.decode(outputs[0]))

# %%
######################## DO NOT MODIFY ########################
# Download the dataset
if __name__ == '__main__':
    ds = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations")
    print(ds['train'][0])

# %%
############ paste your HuggingFace access token here! ############

if __name__ == '__main__':
    # Authenticate interactively; never save an access token in this notebook.
    login()

# %% [markdown]
# # Part 1: Full-model fine-tuning on instruction dataset (1.5 point)
# 
# Before we implement the LoRA fine-tuning workflow, we will first establish a baseline using **full-model fine-tuning**. During instruction fine-tuning, it is common to apply a template to the dataset to format inputs and outputs into a consistent conversational structure that the model can learn from. This templated dataset is then used to fine-tune the LLM.
# 
# The base-model is trained to predict the next token and may not inherently understand what a “user message” or an “assistant response” is. Templates impose a conversation structure to the text, from which the model is trained to predict when the assistant's turn is and what style of output to produce. For instance:
# 
# ```
# <|user|>: What is 1+1?
# <|assistant|>: It is 2.
# ```
# 
# In this section, you will write your own functions required to fine-tune the model (e.g. processing the original dataset, creating the training loop or using a Trainer), similar to what you have implemented in previous assignments.
# 
# We will fine-tune the model on the *everyday-conversations* split of the SmolTalk dataset, which contains multi-turn conversations between a user and an assistant across a wide range of topics (sports, fashion, health, entertainment, and more). After fine-tuning, you will see how even a simple instruction-tuning approach can significantly improve generation quality.

# %% [markdown]
# ## 1.a Convert the dataset to chat template (0.25 point)
# 
# **TODO**
# * Complete the apply_my_chat_template() function to convert a raw text data into a chat-templated format. You can define your own chat template, or look up any common chat templates used in practice.
# 
# Given a list of user-assistant messages, your function should convert it into a single formatted string. For instance:
# ```
# user_input = [{'content': 'how are you?', 'role': 'user'},
#               {'content': "I'm good, thanks! And you?", 'role': 'assistant'}
# ]
# templated_output = apply_my_chat_template(user_input)
# print(templated_output)
# -----------------------------------------
# <|im_start|><|user|>: how are you?<|im_end|>
# <|im_start|><|assistant|>: I'm good, thanks! And you?<|im_end|>
# -----------------------------------------
# ```

# %%
    ################ YOUR CODE ################
    # TODO: given a list user-assistant interactions, create a formatted string
    #       with "user" and "assistant" headers
    ###########################################

def apply_my_chat_template(messages: List) -> str:
    """Keep the same role delimiters for training and generation."""
    return '\n'.join(
        f"<|im_start|><|{message['role']}|>: {message['content']}<|im_end|>"
        for message in messages
    )

# %%
if __name__ == '__main__':
    ############ TESTING THE TEMPLATE CODE ############
    formatted_input = apply_my_chat_template([{'content': 'hi there!', 'role': 'user'},
                                              {'content': 'hi, how is it going?', 'role':'assistant'}])
    print(formatted_input)

# %% [markdown]
# ## 1.b Fine-tuning the model (1.25 point)
# 
# Unlike LLMs with a classification head, which output one of a fixed set of labels (such as the model used in Homework 8), SmolLM2 generates open-ended text responses. There are multiple ways to evaluate the quality of such generative models. In this assignment we will use the validation loss after fine-tuning as the quantitative measure of model quality. In addition, you will design a set of custom prompts to qualitatively compare the model’s responses before and after fine-tuning.
# 
# Your fine-tuned model will be evaluated using the check_validation_loss() function. The function takes your fine-tuned model, the tokenizer, apply_my_chat_template(), and the original dataset.
# 
# **TODO**
# * Define your **custom prompts (10 total)** used to evaluate the model generation quality.
# * Complete the **count_trainable_parameter()** function to count the number of tunable parameters.
# * Set up your own **training function** to run training. Achieve validation loss < 1.1.

# %%
##################### DO NOT MODIFY THE CODE! #####################
def check_validation_loss(model, tokenizer, my_template_function, dataset):

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenized_dataset = dataset.map(lambda x: tokenizer(my_template_function(x['messages'])))
    tokenized_dataset = tokenized_dataset.map(lambda x: {"labels": x['input_ids']})

    tokenized_dataset = tokenized_dataset.select_columns(['input_ids','labels','attention_mask'])
    tokenized_dataset.set_format("torch")

    valid_dataloader = DataLoader(tokenized_dataset['test'],
                                  batch_size=1)

    model.to(device)
    batch_loss = []
    with torch.no_grad():
        for batch in valid_dataloader:
            out = model(**{k:v.to(device) for k, v in batch.items()})
            batch_loss.append(out.loss)

    avg_loss = sum(batch_loss) / len(batch_loss)

    return avg_loss

# %%
    ########################### YOUR CODE ###########################
    # TODO: count the total number of tunable parameters
    # HINT: for the default SmolLM2-135M, the function returns around ~135M.
    #       for LoRA training, this value is much smaller.
    #############################################################

def count_trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)

# %%
########################### YOUR PROMPTS ###########################
# TODO: define 10 user prompts to assess the model quality
# just as an example

YOUR_PROMPTS = [[{'role': 'user', 'content': 'Why is the sky blue?'}], [{'role': 'user', 'content': 'Suggest a quick vegetarian dinner using rice and beans.'}], [{'role': 'user', 'content': 'How can I politely decline an invitation to a party?'}], [{'role': 'user', 'content': 'Explain the difference between weather and climate in two sentences.'}], [{'role': 'user', 'content': 'I am new to running. How should I start without overdoing it?'}], [{'role': 'user', 'content': 'Give me three practical ways to save water at home.'}], [{'role': 'user', 'content': 'Write a short thank-you message to a friend who helped me move.'}], [{'role': 'user', 'content': 'What could I do indoors with friends on a rainy afternoon?'}], [{'role': 'user', 'content': 'How do I organize my study time when I have two exams next week?'}], [{'role': 'user', 'content': 'What questions should I ask before adopting a cat?'}]]

# %%
#################### CHECK MODEL GENERATION BEFORE FINE-TUNING ####################
if __name__ == '__main__':
    for idx, p in enumerate(YOUR_PROMPTS):
        templated_ipnut = apply_my_chat_template(p) + '\n<|im_start|><|assistant|>: '
        tokenized_input = tokenizer(templated_ipnut, return_tensors='pt')
        out = model_full.generate(**{k:v.to(device) for k, v in tokenized_input.items()}, max_new_tokens=50)

        print(f"{idx}")
        print(">>> Raw input text: ", p)
        print(">>> Templated output: ", templated_ipnut)
        print(">>> Model full output: \n" , tokenizer.decode(out[0]))
        print('\n')

# %%
# TODO: write any training code necessary to run full model fine-tuning of SmolLM2
#       on the instruction dataset. Keep it under `if __name__ == '__main__':`
#       to avoid having the code run during autograding.

def train_instruction_model(model, tokenizer, dataset, save_dir, learning_rate,
                            epochs, target_loss, batch_size=2, accumulation=8):
    """Train on conversations; retain the best validation checkpoint and resume by epoch."""
    import os
    import math
    import random
    from pathlib import Path
    from torch.utils.data import DataLoader
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    device = next(model.parameters()).device
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = False
    # BF16 keeps model/optimizer weights in FP32 while reducing activation cost on CUDA.
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    def tokenize(example):
        return tokenizer(apply_my_chat_template(example['messages']),
                         truncation=True, max_length=model.config.max_position_embeddings)
    train = dataset['train'].map(tokenize, remove_columns=dataset['train'].column_names)
    def collate(examples):
        batch = tokenizer.pad(examples, padding=True, return_tensors='pt')
        batch['labels'] = batch['input_ids'].clone()
        batch['labels'][batch['attention_mask'] == 0] = -100
        return batch
    loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                        collate_fn=collate, num_workers=0)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(loader) / accumulation)
    total_steps = steps_per_epoch * epochs
    warmup = max(1, int(0.05 * total_steps))
    def lr_multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    resume_path = path / 'resume.pt'
    best_path = path / 'best_trainable.pt'
    start, best_loss, history = 0, float('inf'), []
    if resume_path.exists():
        state = torch.load(resume_path, map_location='cpu', weights_only=False)
        model.load_state_dict(state['weights'], strict=False)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best_loss, history = state['epoch'], state['best_loss'], state['history']
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda' and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        print(f'Resuming after epoch {start}; best validation loss {best_loss:.4f}')
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    def weights():
        return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                if name in trainable_names}
    for epoch in range(start, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        token_loss, token_count = 0.0, 0
        # Normalize each accumulation window by its actual number of target tokens.
        window_tokens = 0
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            count = int((batch['labels'][:, 1:] != -100).sum())
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss; inspect inputs and learning rate.')
            (loss * count).backward()
            window_tokens += count
            token_loss += loss.item() * count
            token_count += count
            if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                for parameter in parameters:
                    if parameter.grad is not None:
                        parameter.grad.div_(window_tokens)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                window_tokens = 0
            if (step + 1) % 100 == 0:
                print(f'Epoch {epoch+1}/{epochs}, batch {step+1}/{len(loader)}, '
                      f'token-average loss {token_loss/token_count:.4f}', flush=True)
        model.eval()
        validation_loss = float(check_validation_loss(model, tokenizer, apply_my_chat_template, dataset))
        history.append({'epoch': epoch+1, 'train_loss': token_loss/token_count,
                        'validation_loss': validation_loss})
        print(history[-1], flush=True)
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(weights(), best_path)
        state = {'weights': weights(), 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'epoch': epoch+1,
                 'best_loss': best_loss, 'history': history, 'rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        temporary = path / 'resume.tmp'
        torch.save(state, temporary)
        os.replace(temporary, resume_path)
        import json
        (path / 'training_history.json').write_text(json.dumps(history, indent=2))
        if best_loss < target_loss:
            break
    if not best_path.exists():
        raise RuntimeError('No trained checkpoint exists.')
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True), strict=False)
    model.eval()
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    print(f'Best measured validation loss: {best_loss:.4f}; target: {target_loss:.2f}')
    if best_loss >= target_loss:
        print('Target not reached. Tune the configuration and use a new checkpoint directory.')
    return history


if __name__ == '__main__':
    full_history = train_instruction_model(
        model_full, tokenizer, ds, f'{MODEL_SAVE_PATH}/hw10_full_training',
        learning_rate=5e-5, epochs=6, target_loss=1.08)

# %%
################### CHECK THE VALIDATION LOSS ###################
if __name__ == '__main__':
    full_valid_loss = check_validation_loss(model_full, tokenizer, apply_my_chat_template, ds)
    print(full_valid_loss)

# %%
#################### CHECK MODEL GENERATION AFTER FINE-TUNING ####################
if __name__ == '__main__':
    for idx, p in enumerate(YOUR_PROMPTS):
        templated_ipnut = apply_my_chat_template(p) + '\n<|im_start|><|assistant|>: '
        tokenized_input = tokenizer(templated_ipnut, return_tensors='pt')
        out = model_full.generate(**{k:v.to(device) for k, v in tokenized_input.items()}, max_new_tokens=50)

        print(f"{idx}")
        print(">>> Raw input text: ", p)
        print(">>> Templated output: ", templated_ipnut)
        print(">>> Model full output: \n" , tokenizer.decode(out[0]))
        print('\n')

# %%
############### TO SUBMIT ###############
#########################################

# Hub identity comes from the authenticated account, not an access token in source.
YOUR_HF_USER_NAME = "Priyanshu2903"
YOUR_FULL_MODEL_REPO_NAME = "smollm2-hw10-full-instruction"
if __name__ == '__main__':
    assert HfApi().whoami()['name'] == YOUR_HF_USER_NAME, 'Sign in to the intended account.'
    print('Hugging Face account:', YOUR_HF_USER_NAME)

# %%
######### SAVE THE MODEL WEIGHTS #########
if __name__ == '__main__':

    # first, save locally
    model_full.save_pretrained(f"{MODEL_SAVE_PATH}/{YOUR_FULL_MODEL_REPO_NAME}")
    tokenizer.save_pretrained(f"{MODEL_SAVE_PATH}/{YOUR_FULL_MODEL_REPO_NAME}")

    # then upload to huggingface
    api = HfApi()
    api.create_repo(YOUR_FULL_MODEL_REPO_NAME, exist_ok=True, repo_type="model")
    api.upload_folder(
        folder_path=f"{MODEL_SAVE_PATH}/{YOUR_FULL_MODEL_REPO_NAME}",
        repo_id=f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}"
    )

# %% [markdown]
# **!!IMPORTANT!!**
# * Make sure the model you uploaded can be downloaded without error as expected. If it doesn't, it will cause an error later during the autograding:
# 
# ```
# model_loaded = AutoModelForCausalLM.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}", torch_dtype=torch.float32)
# tokenizer_loaded = AutoTokenizer.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}")
# 
# model_loaded.to(device)
# check_validation_loss(model_loaded, tokenizer_loaded, apply_my_chat_template, ds) # check this value matches the validation loss for your finetuned model
# ```

# %% [markdown]
# # Part 2: Motivating low-rank adaptation (LoRA) training (0.5 point)
# 
# When we fine-tune a pretrained model, we are effectively learning an update to the model’s weight matrices:
# $$W' = W + \Delta W$$
# where $W$ is the pretrained weights (frozen) and $\Delta W $ is the learned task-specific update.
# 
# Instead of learning a full matrix $\Delta W \in \mathbb{R}^{d \times k}$,
# LoRA assumes that this update has low intrinsic rank.
# That is, we can approximate:
# 
# $$\Delta W \approx s \cdot B A$$
# 
# where $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, and $r \ll \min(d, k)$ (the *rank* of the update).
# The model’s forward pass becomes:
#    $
#    y = (W + s \cdot B A) x
#    $,
# where $s$ is a scaling factor ($\alpha / r$, with $\alpha$ a hyperparameter) that balances the LoRA update magnitude.
# 
# In this section, you will check whether the full fine-tuning update $\Delta W$ (between the base model and its fine-tuned version) is approximately low-rank.
# 
# **TODO**
# * Implement the reconstruction_err() function, which computes the reconstruction error of a matrix when it is approximated using its top-rank components. This helps us analyze whether the LoRA's low-rank assumption always holds. If it does not, what does this implies for the performance of LoRA fine-tuning?

# %%
################## DO NOT CHANGE ##################
def plot_reconstruction_error(df):
    ncols=3
    nrows=2
    f, axes = plt.subplots(ncols=ncols, nrows=nrows, figsize=(10,6))

    num_lines = 30
    cmap = cm.get_cmap("viridis")

    for idx, target_module in enumerate(['k_proj','q_proj','o_proj','v_proj','up_proj','gate_proj']):
        for i, col in enumerate([c for c in df.columns if target_module in c]):
            color = cmap(i / (num_lines - 1))
            axes[idx//3][idx%3].plot(df['rank'], df[col], color=color, label=col, marker='.')
        axes[idx//3][idx%3].set_title(target_module)

    plt.show()

# %%
# SVD does not support bfloat16
    ############### YOUR CODE ###############
    # TODO:
    # 1. Perform SVD on the matrix W and compute its best rank-r approximation
    #    by reconstructing W' using the top-r singular values and corresponding vectors.
    # 2. Return the reconstruction error as the Frobenius norm between W and W', ||W - W'||_F
    # 3. Return the error as a scalar torch tensor (e.g. the output of torch.linalg.norm), not a Python float
    # NOTE: 1. Use torch instead of numpy to perform svd
    #       2. When given r > rank of the matrix, use r=matrix rank to approximate W' !
    #########################################

def reconstruction_err(W, r):
    W = W.float()
    if W.ndim != 2 or r < 0:
        raise ValueError('Expected a matrix and a nonnegative rank.')
    left_vectors, singular_values, right_vectors_t = torch.linalg.svd(W, full_matrices=False)
    rank = min(int(r), len(singular_values))
    approximation = (left_vectors[:, :rank] * singular_values[:rank]) @ right_vectors_t[:rank]
    return torch.linalg.vector_norm(W - approximation)

# %% [markdown]
# We are now going to load the base model and the model you have just fine-tuned to compute the $\Delta W$ between the two models. Then, you will analyze whether $\Delta W$ indeed has low intrinsic dimensionality by
# 
# 1. computing the reconstruction error of $\Delta W$ when it is approximated using its top-r components, and
# 2. plotting how the error converges towards 0 as r increases.
# 
# Does the plot imply that some modules / layers have higher rank than others?

# %%
if __name__ == '__main__':

    # load the base model and the model we trained!
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model1 = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float32)
    model2 = AutoModelForCausalLM.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}", torch_dtype=torch.float32)

# %%
################ VISUALIZATION CODE (could take a few minutes to run) ################
if __name__ == '__main__':
    # To visualize the reconstruction error
    d = {}
    for name, p in model1.named_parameters():
        if 'self_attn' in name or 'mlp' in name:
            w1 = model1.state_dict()[name]
            w2 = model2.state_dict()[name]
            d[name] = {}
            for r in [1, 8, 32, 64, 128, 256, 576]:
                w_delta = w1 - w2
                d[name][r] = reconstruction_err(w_delta, r)

    # create a dataframe
    df = pd.DataFrame(d).reset_index().rename(columns={'index':'rank'})

    # plot; earlier layers (close to 0) have darker colors
    plot_reconstruction_error(df)

# %% [markdown]
# # Part 3: LoRA fine-tuning (3 points)
# 
# 
# In this section, you will implement parameter-efficient training using LoRA. You will define a custom LoRA layer and attach it to each target module in the model. During training, only the LoRA parameters will be updated while the original model weights remain frozen. The choice of rank (*r*) plays an important role in both performance and efficiency.
# 
# How does the number of trainable parameters change as we vary the rank? Is the model performance affected? To explore this trade-off, you can perform a hyperparameter sweep over different values of *r* to determine which setting offers the best balance between performance and efficiency.

# %% [markdown]
# ## 3.a Create a LoRA model by injecting a custom LoRA layer (0.75 point)
# 
# 
# When we fine-tune a pretrained model, we are effectively learning an update to the model’s weight matrices:
# $$W' = W + \Delta W$$
# where $W$ is the pretrained weights (frozen) and $\Delta W $ is the learned task-specific update.
# 
# Instead of learning a full matrix $\Delta W \in \mathbb{R}^{d \times k}$,
# LoRA assumes that this update has low intrinsic rank.
# That is, we can approximate:
# 
# $$\Delta W \approx s \cdot B A$$
# 
# where $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, and $r \ll \min(d, k)$ (the *rank* of the update).
# The model’s forward pass becomes:
#    $
#    y = (W + s \cdot B A) x
#    $,
# where $s$ is a scaling factor ($\alpha / r$, with $\alpha$ a hyperparameter) that balances the LoRA update magnitude.
# 
# 
# In this section, define a custom linear layer for LoRA. It should 1. initialize the A and B matrices, and 2. implement a forward pass that applies the LoRA update to the original layer output.
# 
# 
# **TODO**
# * Complete the LoRALinear class, which creates the low-rank A and B matrices and adds the LoRA output to the original linear layer’s output.

# %%
if __name__ == '__main__':
    checkpoint = "HuggingFaceTB/SmolLM2-135M"
    model_lora  = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float32)

# %%
        ################# YOUR CODE #################
        # TODO: LoRA parameters
        #       randomly initialize A matrix
        #       then initialize B matrix as 0 matrix
        # HINT: create A and B with dtype=base_layer.weight.dtype to match the base layer
        #############################################
        ################# YOUR CODE #################
        # NOTE: LoRALinear(x) shape should be the same as
        #       base_layer(x) shape
        #############################################

class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, in_features: int,
                 out_features: int, r: int, alpha: int):
        super().__init__()
        if r <= 0:
            raise ValueError('LoRA rank must be positive.')
        self.base_layer = base_layer
        self.in_features, self.out_features = in_features, out_features
        self.r, self.alpha = r, alpha
        self.scaling = alpha / r
        self.A = nn.Parameter(base_layer.weight.new_empty(r, in_features))
        self.B = nn.Parameter(base_layer.weight.new_zeros(out_features, r))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, x):
        rank_features = torch.nn.functional.linear(x, self.A)
        return self.base_layer(x) + self.scaling * torch.nn.functional.linear(rank_features, self.B)

# %% [markdown]
# ## 3.b Inject the custom layer into the base model (0.75 point)
# 
# Inject the custom LoRA layer into the base model by iterating over its modules and replacing each target linear layer with a LoRALinear module.
# 
# **TODO**
# * Complete **replace_target_with_lora_layer()** to  locate each target module and replace it with a LoRALinear instance containing the LoRA A and B matrices.

# %%
            ####################### YOUR CODE #######################
            # TODO: iterate through the model modules to find the target modules
            #       then replace it with the LoRALinear
            # HINT: Once you find the target module and its parent module,
            #       you can replace target module using setattr(parent_module, target_module_name, your_LoRALinear)
            ##########################################################

def replace_target_with_lora_layer(model, r: int, alpha: int,
                                   target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']) -> None:
    # Snapshot traversal before replacing children so mutation cannot invalidate iteration.
    for name, module in list(model.named_modules()):
        if name.split('.')[-1] in target_modules and isinstance(module, nn.Linear):
            parent_name, _, child_name = name.rpartition('.')
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, LoRALinear(module, module.in_features,
                                                  module.out_features, r, alpha))

# %%
############ CHECK THE LORA INJECTION (on a throwaway model) ############
if __name__ == '__main__':
    test_model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float32)
    targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    replace_target_with_lora_layer(test_model, r=8, alpha=16, target_modules=targets)
    for name, m in test_model.named_modules():
        if name.split('.')[-1] in targets and not isinstance(m, LoRALinear):
            print("Incorrect!", name)
            break
    else:
        print("All target modules replaced.")


# %% [markdown]
# ## 3.c Freeze the base model weights for parameter-efficient fine-tuning (0.5 point)
# 
# Finally, ensure that only the LoRA A and B matrices remain trainable by freezing all other model parameters.
# 
# **TODO**
# * Complete **set_requires_grad_for_lora()** so that only the LoRA parameters require gradients, while all base model weights are frozen.
# 

# %%
        ####################### YOUR CODE #######################
        # TODO: Freeze the base model weight, and only set requires_grad=True
        #       for A and B matrices
        ##########################################################

def set_requires_grad_for_lora(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.A.requires_grad_(True)
            module.B.requires_grad_(True)

# %% [markdown]
# ## 3.d Train LoRA model (1 point)
# 
# Fine-tune the LoRA model on the dataset. Do the same learning rate and number of epochs used for full-model fine-tuning still work here? If not, consider varying the learning rates and LoRA ranks to find the best configuration.
# 
# **TODO**
# * **Fine-tune the LoRA model** on the everyday-conversations dataset. Achieve validation loss < 1.05.
# * Compare the LoRA-fine-tuned model with the full fine-tuned model. Which one achieves lower validation loss? Which produces better generations?
# * After fine-tuning, upload the adapters to HuggingFace.

# %%
# TODO: Put your final hyperparameter values here (TO SUBMIT)

LORA_HYPERPARM = {
    'rank': 32,
    'alpha': 64,
    'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                       'gate_proj', 'up_proj', 'down_proj'],
}

# %%
############ TO PREPARE FOR LORA TRAINING ############
if __name__ == '__main__':
    print("Before setting the LoRA: ", count_trainable_parameters(model_lora))
    replace_target_with_lora_layer(model_lora,
                                   r=LORA_HYPERPARM['rank'],
                                   alpha=LORA_HYPERPARM['alpha'],
                                   target_modules=LORA_HYPERPARM['target_modules']
                                   )
    set_requires_grad_for_lora(model_lora)
    print("After setting the LoRA: ", count_trainable_parameters(model_lora))
    model_lora.to(device)

# %%
############### TO SUBMIT ###############
YOUR_LORA_ADAPTER_REPO_NAME = "smollm2-finetuned-chat-instruct-lora-adapters"
#########################################

# %%
# TODO: again, write any training code necessary to run the LoRA fine-tuning.
#       Keep it under `if __name__ == '__main__':` to avoid having the code run during autograding.

if __name__ == '__main__':
    # Move earlier models off the GPU before allocating optimizer state for LoRA.
    model_full.cpu()
    if 'test_model' in globals():
        del test_model
    torch.cuda.empty_cache()
    model_lora.to(device)
    lora_history = train_instruction_model(
        model_lora, tokenizer, ds, f'{MODEL_SAVE_PATH}/hw10_lora_training',
        learning_rate=3e-4, epochs=10, target_loss=1.03)

# %%
#################### CHECK THE MODEL GENERATION AFTER FINE-TUNING ####################
if __name__ == '__main__':
    final_val_loss = check_validation_loss(model_lora, tokenizer, apply_my_chat_template, ds)
    print("Validation loss: ", final_val_loss)

    for idx, p in enumerate(YOUR_PROMPTS):
        templated_ipnut = apply_my_chat_template(p) + '\n<|im_start|><|assistant|>: '
        tokenized_input = tokenizer(templated_ipnut, return_tensors='pt')
        out = model_lora.generate(**{k:v.to(device) for k, v in tokenized_input.items()},
                                  max_new_tokens=50,
                                  eos_token_id=tokenizer.eos_token_id)
        print(f"{idx}")
        print(">>> Raw input text: ", p)
        print(">>> Templated output: ", templated_ipnut)
        print(">>> Model output: \n" , tokenizer.decode(out[0]))
        print('\n')

# %%
######### SAVE THE LORA ADAPTER WEIGHTS ONLY AND UPLOAD TO HUB #########
if __name__ == '__main__':

    # first, save the adapter (trained A,B matrices) and the tokenizer locally
    adapters = {k: v.cpu() for k, v in model_lora.state_dict().items() if ".A" in k or ".B" in k}
    os.makedirs(f"{MODEL_SAVE_PATH}/{YOUR_LORA_ADAPTER_REPO_NAME}", exist_ok=True)
    torch.save(adapters, f"{MODEL_SAVE_PATH}/{YOUR_LORA_ADAPTER_REPO_NAME}/lora_adapters.pt")
    tokenizer.save_pretrained(f"{MODEL_SAVE_PATH}/{YOUR_LORA_ADAPTER_REPO_NAME}")

    # then push the folder to hub
    api = HfApi()
    api.create_repo(YOUR_LORA_ADAPTER_REPO_NAME, exist_ok=True, repo_type='model')
    api.upload_folder(
        folder_path = f'{MODEL_SAVE_PATH}/{YOUR_LORA_ADAPTER_REPO_NAME}',
        repo_id=f'{YOUR_HF_USER_NAME}/{YOUR_LORA_ADAPTER_REPO_NAME}'
    )

# %% [markdown]
# To load your trained adapter to the base model, we can reconstruct the model by:

# %%
if __name__ == '__main__':
    checkpoint = "HuggingFaceTB/SmolLM2-135M"
    model_loaded  = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float32)

    # attach default lora adapters
    replace_target_with_lora_layer(model_loaded,
                                   r=LORA_HYPERPARM['rank'],
                                   alpha=LORA_HYPERPARM['alpha'],
                                   target_modules=LORA_HYPERPARM['target_modules'],
                                   )

    # load the trained adapter from Hub
    url = hf_hub_url(repo_id=f"{YOUR_HF_USER_NAME}/{YOUR_LORA_ADAPTER_REPO_NAME}",
                    filename="lora_adapters.pt")
    tokenizer_loaded = AutoTokenizer.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_LORA_ADAPTER_REPO_NAME}")
    response = requests.get(url)
    response.raise_for_status()
    adapter_bytes = BytesIO(response.content)
    adapter_state_dict = torch.load(adapter_bytes)

    # load the trained adapter to the model, replacing the default weights
    model_loaded.load_state_dict(adapter_state_dict, strict=False)

    # check the validation loss
    valid_loss_loaded = check_validation_loss(model_loaded, tokenizer_loaded, apply_my_chat_template, ds)
    print(valid_loss_loaded)

# %% [markdown]
# ## Interpreting the results
# 
# The best rank-$r$ approximation keeps the $r$ largest singular values. Its squared Frobenius error is $\sum_{i>r}\sigma_i^2$. A steep initial decline supports a small-rank approximation; a slow decline means more directions are needed. Relative errors help compare layers with different update norms. If useful directions fall outside the rank budget, LoRA may not match full fine-tuning.
# 
# For input width $k$ and output width $d$, LoRA trains $r(k+d)$ parameters instead of $dk$ base weights. Doubling the rank doubles the adapter parameter count for fixed target modules. Higher rank gives more flexibility, but does not guarantee a lower validation loss. This run uses rank 32; it does not establish an optimal rank through a sweep.
# 

# %% [markdown]
# ## Measured results and comparison
# 
# Full fine-tuning reached validation loss **0.8812** after one epoch. LoRA reached **0.9934** after two epochs. Both pass the assignment thresholds, respectively 1.1 and 1.05, using the supplied validation function. Full fine-tuning has the lower loss on this validation set.
# 
# Full fine-tuning updated **134,515,008** parameters; LoRA updated **9,768,960**, or **7.26%** as many. The full-model learning rate was $5\times10^{-5}$. LoRA used $3\times10^{-4}$, rank 32 and $\alpha=64$. These settings worked, but the runs do not show that the full-model learning rate would fail for LoRA: that would require a controlled comparison.
# 
# The update matrices are not exactly low rank. At rank 32, the median residual error relative to rank 1 is about 0.49–0.60 for the attention projections and 0.71–0.72 for the up and gate projections. The MLP updates retain more relative error at this rank. Key and value curves reach zero earlier partly because their matrices have only 192 output rows. Their smaller maximum possible rank must be considered before interpreting this as stronger evidence for low intrinsic rank.
# 
# Both trained models improve the sky-color response: the base model repeats that the sky contains blue and green, whereas the trained models discuss light scattering. Neither consistently follows instructions. Both include meat in the vegetarian dinner. The full model misses the two-sentence limit on weather versus climate; LoRA gives an initial two-sentence answer but then invents further conversation turns. LoRA also repeats section numbers instead of giving three water-saving tips. The full model has better validation loss, but the ten qualitative examples do not establish that it is better on every prompt. Repetition, unwanted conversation continuation and missed constraints remain weaknesses.
# 
# Hugging Face publication status: Uploaded and publicly reloaded.
# 
# Both repositories were downloaded without authentication and evaluated with the supplied validation function. The downloaded full model scored **0.881158** and the downloaded LoRA adapters scored **0.993436**, matching the local results within numerical precision.
# 
# - Full model: https://huggingface.co/Priyanshu2903/smollm2-hw10-full-instruction
# - LoRA adapters: https://huggingface.co/Priyanshu2903/smollm2-finetuned-chat-instruct-lora-adapters
# 


"""
# Collaboration / External Help
Disclose any help you used (LLM usage, blogs, search, Github links, etc) and collaborations with your classmates. If you  completed the homework on your own, you can leave this part empty.

> LLM assistance used
"""
