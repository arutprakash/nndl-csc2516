# %% [markdown]
# # Homework 7 - Attention
# CSC413/2516: Neural Networks and Deep Learning
# 
# As with previous homeworks, replace "## Your Code" lines with your implementation.
# 
# 
# In this homework, you will implement various attention mechanisms to solve
# sequence problems. You'll start with basic attention pooling and progressively
# build up to multi-head attention with different operations.
# 
# Grading:
# - Data collation: 0.3
# - Attention: 3.2
# - Trainer and training: 0.6
# - Multi-head attention: 0.9
# 
# You don't need to use GPU for this homework.

# %% [markdown]
# ## Set-up

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Literal, Dict, Optional
from torch.utils.data import Dataset, DataLoader, random_split
import random

SEED = 42


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

set_seed()

# %% [markdown]
# # Part 1: Data collation (0.3 point)
# 
# 
# First, you will implement a form of attention called *attention pooling* to solve the "addition problem". The addition problem was introduced in [the LSTM paper](https://www.bioinf.jku.at/publications/older/2604.pdf) as a way to test whether an RNN could propagate information across many time steps. In the addition problem, the model is given a sequence of 2D vectors in the format:
# 
# | Pos 0 | Pos 1 | Pos 2 | Pos 3 | Pos 4 | ... | ... | ... | ... |  ... |  ... |
# |-----|------|-----|-----|------|-----|------|-----|-----|-----|-----|
# | 0.5 | -0.7 | 0.3 | 0.1 | -0.2 | ... | -0.5 | 0.9 | ... | 0.8 | 0.2 |
# | 0   |   0  |  1  |  0  |   0  |     |   0  |  1  |     |  0  |  0  |
# 
# The first dimension of each vector in the sequence is a random number between 0 and 1. The second dimension is 0 for all entries of the sequence except for 2 of the entries, where it is 1. The goal of the addition problem is to output the sum of the values in the first dimension at the two indices where the second dimension is 1. In the example above, the target would be 0.9 + 0.3 = 1.2. Below is a code snippet that generates a sequence and its target for the addition problem.
# 
# The dataset may contain sequences of different lenghts, i.e. one example could have 50 items while another could have only 10. Tensors should have coherent shapes, i.e. each sample should have the same number of items. Your first task is to implement the `collate_fn` where you will append `PAD_ID` to the shorter sequences so that each sequence will appear the same length. Later when you are implementing the model, you will ignore these indices so that the function is computed only on the actual elements of the sequence.
# 
# You can read more about how PyTorch's dataloader processes samples [here](https://docs.pytorch.org/docs/stable/data.html).

# %%
## don't change the following code

PADDING_ID = 100
NUM_SAMPLES = 1000
MAX_SEQ_LEN = 50


def generate_sequence_problem(
    sequence_length: int = 50,
    k: int = 2,
    problem_type: Literal["add", "multiply", "mask"] = "add",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a k-way sequence problem.

    Args:
        sequence_length: Length of the sequence
        k: Number of positions to mark (default 2)
        problem_type: 'add', 'multiply', or 'average'

    Returns:
        sequence: tensor of shape (sequence_length, 2)
        target: scalar tensor with the target value

    The sequence has:
    - First dimension: random values in [-1, 1]
    - Second dimension: 0 everywhere except k positions marked with 1

    Targets:
    - 'add': sum of marked values
    - 'multiply': product of marked values
    - 'average': mean of marked values
    """
    sequence = np.zeros((sequence_length, 2))
    ## Randomly sample the numbers in the input sequence
    sequence[:, 0] = np.random.uniform(-1, 1, sequence_length)

    random_indices = np.random.choice(sequence_length, size=k, replace=False)
    sequence[random_indices, 1] = 1

    marked_values = sequence[random_indices, 0]

    if problem_type == "add":
        target = marked_values.sum()
    elif problem_type == "multiply":
        target = marked_values.prod()
    elif problem_type == "average":
        target = marked_values.mean()
    else:
        raise ValueError(f"Unknown problem_type: {problem_type}")

    return torch.tensor(sequence, dtype=torch.float32), torch.tensor(
        [target], dtype=torch.float32
    )


class SequenceData(Dataset):
    def __init__(
        self,
        num_samples: int = NUM_SAMPLES,
        max_seq_len: int = MAX_SEQ_LEN,
        padding_id: int = PADDING_ID,
        k: int = 2,
        problem_type: Literal["add", "multiply", "average"] = "add",
        variable_len: bool = False,
    ) -> None:
        """

        Args:
            k: Number of positions to mark
            variable_len: If True, generate sequences of random length between k and max_seq_len
        """
        super().__init__()
        self.padding_id = padding_id
        self.k = k
        self.max_seq_len = max_seq_len
        data = [
            generate_sequence_problem(
                sequence_length=random.randint(k, MAX_SEQ_LEN)
                if variable_len
                else max_seq_len,
                k=k,
                problem_type=problem_type,
            )
            for _ in range(num_samples)
        ]
        self.X = [d[0] for d in data]
        self.y = [d[1] for d in data]

    def __getitem__(self, index):
        item = {
            "inputs": self.X[index],
            "targets": self.y[index],
        }
        return item

    def __len__(self):
        return len(self.X)


# %%
def collate_fn(batch: List[Dict[str, torch.Tensor]]):
    targets = torch.stack([item["targets"] for item in batch], dim=0)
    inputs = nn.utils.rnn.pad_sequence(
        [item["inputs"] for item in batch], batch_first=True, padding_value=PADDING_ID
    )
    attention_mask = torch.ones(
        (len(batch), inputs.shape[1]), dtype=torch.bool, device=inputs.device
    )
    for i, item in enumerate(batch):
        attention_mask[i, : item["inputs"].shape[0]] = 0

    return {
        "inputs": inputs,
        "targets": targets,
        "attention_mask": attention_mask,
    }


# %% [markdown]
# 
# Attention pooling allows a model to reduce a variable-length sequence $\{h_1, h_2, \ldots, h_T\}$ to a fixed-length representation through a learned weighted average:
# 
# \begin{align}
# e_t &= \mathrm{a}(q, h_t) \quad \text{(compute attention scores)} \\
# \alpha_t &= \frac{\exp(e_t)}{\sum_k \exp(e_k)} \quad \text{(normalize to probabilities)} \\
# c &= \sum_{t = 1}^T \alpha_t h_t \quad \text{(weighted sum)}
# \end{align}
# 
# The key component is the **attention energy function** $\mathrm{a}(q, h_t)$, which computes how much the model should attend to each position. The query $q$ is a learnable parameter, and $h_t \in \mathbb{R}^d$ is the input at position $t$.
# 
# ### Attention Mechanisms
# 
# You will implement three different attention energy functions:
# 
# **1. Bahdanau (Additive) Attention:**
# $$\mathrm{a}(q, h_t) = q^\top \tanh(W_a h_t + b_a)$$
# where $q \in \mathbb{R}^q$, $W_a \in \mathbb{R}^{q \times d}$, and $b_a \in \mathbb{R}^q$ are learnable parameters.
# 
# **2. Multiplicative (Luong) Attention:**
# $$\mathrm{a}(q, h_t) = q^\top W_a h_t$$
# Similar to Bahdanau but without the $\tanh$ nonlinearity.
# 
# **3. Scaled Dot-Product Attention:**
# $$\mathrm{a}(q, h_t) = \frac{q^\top h_t}{\sqrt{d}}$$
# No weight matrix—just a scaled dot product. The scaling by $\sqrt{d}$ prevents the dot products from becoming too large.
# 
# 
# ### Network Architecture
# 
# The attention pooling layer converts variable-length sequences into fixed-length vectors, allowing you to use it within a standard feed-forward network. A typical architecture is:
# 
# ```
# Input (batch_size, seq_len, input_dim)
# ↓
# Dense Layer (position-wise)
# ↓
# Attention Pooling → (batch_size, hidden_dim)
# ↓
# Dense Layer
# ↓
# Output Layer → (batch_size, output_dim)
# ```

# %% [markdown]
# # Part 2: Implement Attention (3.2 points)

# %%


# %%
## You are not allowed to use nn.Linear her
## Inside your attention implementations use nn.Parameter only

class BahdanauAttention(nn.Module):
    """
    Bahdanau (Additive) Attention Pooling.
    Computes: e_t = q^T tanh(W_a h_t + b_a)
    """
    def __init__(self, hidden_dim: int, query_dim: int):
        """
        Args:
            hidden_dim: Dimension of input features
            query_dim: Dimension of attention space
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.query_dim = query_dim

        ##########################################
        ## TODO: Initialize parameters for Bahdanau attention
        self.w = nn.Parameter(nn.init.xavier_uniform_(torch.empty((query_dim,hidden_dim))))
        self.b = nn.Parameter(nn.init.zeros_(torch.empty((query_dim))))
        self.query = nn.Parameter(nn.init.normal_(torch.empty((query_dim,1)), mean = 0.0, std = 0.02))
        ##########################################

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                values: Optional[torch.Tensor] = None):
        """
        Args:
            x: Input tensor (keys) of shape (batch_size, seq_len, hidden_dim)
            attention_mask: Optional mask of shape (batch_size, seq_len)
                          where True indicates positions to IGNORE (padding)
            values: Optional separate values tensor of shape (batch_size, seq_len, value_dim)
                   If None, use x as values (self-attention)
        """
        # Use x as values if not provided (self-attention)
        if values is None:
            values = x
        ##########################################
        res = None
        attention_weights = None
        ## TODO: Implement Bahdanau attention
        # 1. Apply weight transformation to keys
        weight_transformation = x @ self.w.T + self.b.squeeze(-1)
        # 2. Apply tanh
        tanh = torch.tanh(weight_transformation)
        # 3. Compute energies
        energies = (tanh @ self.query).squeeze(-1)
        # 4. Apply attention mask if provided
        if attention_mask is not None:
          energies = energies.masked_fill(mask = attention_mask.bool(), value = float("-inf"))
        # 5. Apply softmax to get attention weights
        attention_weights = F.softmax(energies, dim = -1)
        # 6. Apply attention weights to values
        res = torch.matmul(attention_weights.unsqueeze(-2), values).squeeze(-2)
        if values.dim() == 2 and res.shape[-1] == 1:
            res = res.squeeze(-1)
        ##########################################
        return res, attention_weights

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention Pooling.
    Computes: e_t = (q^T h_t) / sqrt(d)
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scale = np.sqrt(hidden_dim)

        ##########################################
        ## TODO: Initialize query parameter
        self.query = nn.Parameter(torch.empty(self.hidden_dim, 1))
        nn.init.uniform_(self.query, -0.1, 0.1)
        ##########################################

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                values: Optional[torch.Tensor] = None):
        """
        Args:
            x: Input tensor (keys) of shape (batch_size, seq_len, hidden_dim)
            attention_mask: Optional mask of shape (batch_size, seq_len)
                          where True indicates positions to IGNORE
            values: Optional separate values tensor of shape (batch_size, seq_len, value_dim)
                   If None, use x as values (self-attention)
        """
        # Use x as values if not provided (self-attention)
        if values is None:
            values = x
        ##########################################
        energies = torch.matmul(x, self.query).squeeze(-1) / self.scale
        if attention_mask is not None:
            mask = attention_mask.to(device=x.device, dtype=torch.bool)
            energies = energies.masked_fill(mask, float("-inf"))
            # An entirely padded row has no context; avoid softmax(-inf, ...).
            energies = energies.masked_fill(mask.all(dim=-1, keepdim=True), 0.0)
        attention_weights = torch.softmax(energies, dim=-1)
        if attention_mask is not None:
            attention_weights = attention_weights.masked_fill(mask, 0.0)
        res = torch.einsum("bs,bsd->bd", attention_weights, values)
        ##########################################
        return res, attention_weights


class MultiplicativeAttention(nn.Module):
    """
    Multiplicative (Luong) Attention Pooling.
    Computes: e_t = q^T W_a h_t (no tanh)
    """
    def __init__(self, hidden_dim: int, query_dim: int):
        """
        Args:
            hidden_dim: Dimension of input features
            query_dim: Dimension of attention space
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.query_dim = query_dim

        ##########################################
        ## TODO: Initialize parameters for Multiplicative attention
        ## No bias
        self.w = nn.Parameter(torch.empty(self.query_dim, self.hidden_dim))
        self.query = nn.Parameter(torch.empty(self.query_dim, 1))
        nn.init.xavier_uniform_(self.w)
        nn.init.uniform_(self.query, -0.1, 0.1)
        ##########################################

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                values: Optional[torch.Tensor] = None):
        """
        Args:
            x: Input tensor (keys) of shape (batch_size, seq_len, hidden_dim)
            attention_mask: Optional mask of shape (batch_size, seq_len)
                          where True indicates positions to IGNORE (padding)
            values: Optional separate values tensor of shape (batch_size, seq_len, value_dim)
                   If None, use x as values (self-attention)
        """
        # Use x as values if not provided (self-attention)
        if values is None:
            values = x
        ##########################################
        projected = torch.matmul(x, self.w.T)
        energies = torch.matmul(projected, self.query).squeeze(-1)
        if attention_mask is not None:
            mask = attention_mask.to(device=x.device, dtype=torch.bool)
            energies = energies.masked_fill(mask, float("-inf"))
            # An entirely padded row has no context; avoid softmax(-inf, ...).
            energies = energies.masked_fill(mask.all(dim=-1, keepdim=True), 0.0)
        attention_weights = torch.softmax(energies, dim=-1)
        if attention_mask is not None:
            attention_weights = attention_weights.masked_fill(mask, 0.0)
        res = torch.einsum("bs,bsd->bd", attention_weights, values)
        ##########################################

        return res, attention_weights




# %%
class AttentionNetwork(nn.Module):
    """
    Complete network with attention pooling.
    Architecture: Dense -> Attention -> Dense -> Output
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        query_dim: int,
        output_dim: int,
        attention_type: Literal["bahdanau", "multiplicative", "scaled_dot"] = "bahdanau"
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.query_dim = query_dim
        self.attention_type = attention_type

        ##########################################
        ## TODO: Create the network architecture
        ## For these layers, you use nn.Linear
        ## Inside your attention implementations use nn.Parameter only
        # Layer 1: Transforms input to hidden dimension
        self.hidden1 = nn.Linear(input_dim, hidden_dim)
        # Layer 2: Attention mechanism
        self.attention_module = {
            "bahdanau": BahdanauAttention(hidden_dim, query_dim),
            "multiplicative": MultiplicativeAttention(hidden_dim, query_dim),
            "scaled_dot": ScaledDotProductAttention(hidden_dim),
        }[attention_type]
        # Layer 3: Second dense layer (after pooling)
        self.hidden2 = nn.Linear(hidden_dim, hidden_dim)
        # Layer 4: Output layer
        self.prediction_head = nn.Linear(hidden_dim, output_dim)
        ##########################################

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                return_attention: bool = False):
        """
        Forward pass with optional attention masking.

        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            attention_mask: Optional mask of shape (batch_size, seq_len)
                          where True indicates positions to IGNORE (padding)
            return_attention: If True, also return attention weights

        Returns:
            output: Predictions of shape (batch_size, output_dim)
            attention_weights (optional): Attention distribution if return_attention=True
        """
        batch_size, seq_len, input_dim = x.shape
        ##########################################
        ## TODO: Implement forward pass
        # 1. First hidden layer (position-wise feedforward)
        ## Hint 1: We first need to map inputs to the embedding space,
        ## this operation should be applied to every item in the input
        ## Hint 2: x is a 3D tensor of shape (batch_size, seq_len, input_dim)
        ## You could reshape the tensor to apply the linear layer to **every** input item
        ## Hint 3: Don't forget to reshape it back before attention
        # 2. Attention pooling
        # Apply attention (x serves as both keys and values here)
        # 3. Second hidden layer
        # 4. Output layer
        x = F.relu(self.hidden1(x.reshape(-1, input_dim))).view(batch_size, seq_len, self.hidden_dim)
        context, attention_weights = self.attention_module(x, attention_mask=attention_mask)
        hidden = F.relu(self.hidden2(context))
        output = self.prediction_head(hidden)
        ##########################################
        if return_attention:
            return output, attention_weights
        return output

    def loss_fn(self, y_hat: torch.Tensor, y: torch.Tensor):
        ##########################################
        ## TODO: Return the loss value
        ## Hint: This is a regression problem. Your model should predict a continuous scalar value.
        loss = torch.mean((y_hat - y) ** 2)
        ##########################################
        return loss

# %%
###################### SANITY CHECK ######################
batch_size, seq_len, input_dim = 2, 50, 2
hidden_dim, query_dim, output_dim = 32, 16, 1

def check_shape(a, shape, name="tensor"):
    """Check the shape of a tensor."""
    assert a.shape == shape, \
            f'{name}\'s shape {a.shape} != expected shape {shape}'

def check_sum(a, expected, dim, name="tensor", tol=1e-5):
    """Check if tensor sums to expected value along dimension."""
    actual = a.sum(dim=dim)
    assert torch.allclose(actual, torch.full_like(actual, expected), atol=tol), \
            f'{name} sum along dim {dim} != {expected}'


if __name__ =="__main__":
    # Test 1: Bahdanau Attention
    bahdanau_attn = BahdanauAttention(hidden_dim, query_dim)
    X = torch.randn(batch_size, seq_len, hidden_dim)
    res, attn_weights = bahdanau_attn(X)

    check_shape(res, (batch_size, hidden_dim), "res")
    check_shape(attn_weights, (batch_size, seq_len), "attention weights")
    check_sum(attn_weights, 1.0, dim=1, name="attention weights")

    # Test 2: Scaled Dot-Product Attention
    scaled_attn = ScaledDotProductAttention(hidden_dim)
    res, attn_weights = scaled_attn(X)

    check_shape(res, (batch_size, hidden_dim), "res")
    check_shape(attn_weights, (batch_size, seq_len), "attention weights")
    check_sum(attn_weights, 1.0, dim=1, name="attention weights")

    # Test 3: Multiplicative Attention
    mult_attn = MultiplicativeAttention(hidden_dim, query_dim)
    res, attn_weights = mult_attn(X)

    check_shape(res, (batch_size, hidden_dim), "res")
    check_shape(attn_weights, (batch_size, seq_len), "attention weights")
    check_sum(attn_weights, 1.0, dim=1, name="attention weights")
    ###########################################################

# %% [markdown]
# # Part 3: Trainer Class (0.6 points)
# - Reuse your `Trainer` class implementation from the RNN homework with a small change (Hint in the forward pass)
# - Implement `predict` function

# %%

class Trainer:
    def __init__(self, max_epochs, batch_size, gradient_clip_val=1, device="cpu", print_every: int=5):
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.gradient_clip_val = gradient_clip_val
        self.device = device
        self.train_loss = []  # record the avg. batch loss every epoch
        self.valid_loss = []  # record the avg. batch loss every epoch
        self.print_every = print_every

    @staticmethod
    def clip_gradients(model, max_norm):
        if max_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

    def get_dataloader(self, data):
        g = torch.Generator()
        g.manual_seed(SEED)
        train_size = int(0.8 * len(data))
        train_data, val_data = random_split(
            data, [train_size, len(data) - train_size],
            generator=torch.Generator().manual_seed(SEED)
        )
        train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True, collate_fn=collate_fn, generator=g)
        valid_loader = DataLoader(val_data, batch_size=self.batch_size, collate_fn=collate_fn)

        return train_loader, valid_loader

    def fit(self, model, data, optimizer=None):
        model.to(self.device)
        if optimizer is None:
            optimizer = torch.optim.Adam(model.parameters(), lr=getattr(model, "lr", 0.008))
        self.train_loss = []
        self.valid_loss = []
        self.raw_valid_loss = []
        self.best_valid_loss = float("inf")
        self.best_epoch = None
        best_state = None
        train_loader, valid_loader = self.get_dataloader(data)

        # Reduce the rate only when validation improvement stalls.
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=1
        )
        for epoch in range(self.max_epochs):
            model.train()
            train_loss = 0
            valid_loss = 0
            ########################### YOUR CODE ###################################
            # TODO: Train the model for max_epochs many steps
            # Complete a single forward and backward pass on a given training batch
            # Record the training loss
            for batch in train_loader:
                optimizer.zero_grad()
                inputs = batch["inputs"].to(self.device)
                targets = batch["targets"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                preds = model(inputs, attention_mask=attention_mask)
                loss = model.loss_fn(preds, targets)
                loss.backward()
                self.clip_gradients(model, self.gradient_clip_val)
                optimizer.step()
                train_loss += loss.item() * inputs.shape[0]
            ########################################################################
            self.train_loss.append(train_loss / len(train_loader.dataset))

            model.eval()
            with torch.no_grad():
                ########################### YOUR CODE ###################################
                # TODO: at the end of each epoch, evaluate the model on the validation set.
                # Complete a single forward pass on a given validation batch
                # Record the validation loss
                for batch in valid_loader:
                    inputs = batch["inputs"].to(self.device)
                    targets = batch["targets"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    preds = model(inputs, attention_mask=attention_mask)
                    loss = model.loss_fn(preds, targets)
                    valid_loss += loss.item() * inputs.shape[0]
                ########################################################################
            epoch_valid_loss = valid_loss / len(valid_loader.dataset)
            self.raw_valid_loss.append(epoch_valid_loss)
            if epoch_valid_loss < self.best_valid_loss:
                self.best_valid_loss = epoch_valid_loss
                self.best_epoch = epoch + 1
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
            scheduler.step(epoch_valid_loss)
            if epoch == self.max_epochs - 1:
                # Return the best observed checkpoint. Re-evaluate it so the
                # final reported loss agrees with the model returned by fit.
                # raw_valid_loss retains the unselected per-epoch history.
                model.load_state_dict(best_state)
                _, _, epoch_valid_loss = self.predict(model, valid_loader)
            self.valid_loss.append(epoch_valid_loss)
            if (epoch + 1) %self.print_every == 0:
                print(
                f"Epoch {epoch + 1} train loss: {self.train_loss[-1]}, validation loss {self.valid_loss[-1]}"
            )

    def predict(self, model, dataloader):
        """
        Generate predictions on a dataset.
        Returns:
            predictions, targets, avg_loss
        """
        model.to(self.device)
        model.eval()

        all_predictions = []
        all_targets = []
        total_loss = 0.0
        num_samples = 0

        with torch.no_grad():
            ########################### YOUR CODE ###################################
            # TODO: Generate predictions for all batches in the dataloader
            # 1. Extract inputs, targets, and attention_mask from batch
            # 2. Move tensors to device
            # 3. Get model predictions
            # 4. Store predictions and targets
            # 5. Compute loss
            for batch in dataloader:
                inputs = batch["inputs"].to(self.device)
                targets = batch["targets"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                preds = model(inputs, attention_mask=attention_mask)
                all_predictions.append(preds.detach().cpu())
                all_targets.append(targets.detach().cpu())
                total_loss += model.loss_fn(preds, targets).item() * preds.shape[0]
                num_samples += preds.shape[0]
            ########################################################################
        if num_samples == 0:
            raise ValueError("Cannot predict on an empty dataloader")
        # Concatenate all predictions and targets
        predictions = torch.cat(all_predictions, dim=0)
        targets = torch.cat(all_targets, dim=0)

        avg_loss = total_loss / num_samples
        return predictions, targets, avg_loss


# %% [markdown]
# Train the model for 15 epochs to achieve val_loss less than
# - Bahdanu: <= 0.00015
# - Scaled dot product: <= 0.0017
# - Multiplicative: <=0.0003

# %%
default_args = {
    "sequence_length": 50,
    "num_samples": NUM_SAMPLES,
    "k": 2,
    "problem_type": "add",
    "print_every": 5,
}
args = {
    "batch_size": 2,
    "num_epochs": 15,
    "lr": 0.008,
    "hidden_dim": 64,
    "query_dim": 32,
    "input_dim": 2,
    "output_dim": 1,
    "gradient_clip_val": 1.0,
}


# %%
if __name__ == "__main__":
    set_seed()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Configuration
    attention_type = "bahdanau"
    problem_type = "add"

    # Create dataset
    data = SequenceData(
        num_samples=default_args["num_samples"],
        max_seq_len=default_args["sequence_length"],
        k=default_args["k"],
        problem_type=problem_type,
        variable_len=True
    )
    for attention_type in ["bahdanau", "scaled_dot", "multiplicative"]:
        print("="*30 + attention_type + "="*30)
        # Create model with specified attention type
        set_seed()
        model = AttentionNetwork(
            input_dim=args["input_dim"],
            hidden_dim=args["hidden_dim"],
            query_dim=args["query_dim"],
            output_dim=args["output_dim"],
            attention_type=attention_type
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=args["lr"])

        # Create trainer
        trainer = Trainer(
            batch_size=args["batch_size"],
            max_epochs=args["num_epochs"],
            gradient_clip_val=args["gradient_clip_val"],
            device=device
        )

        trainer.fit(model, data, optimizer)

        tr, val = trainer.get_dataloader(data)
        preds, targets, avg_loss = trainer.predict(model, val)
        print(f"Held-out MSE: {avg_loss:.8f}")
        fig, axs = plt.subplots(1, 2, figsize=(6, 3))
        fig.suptitle(attention_type)
        axs[0].scatter(preds.flatten().tolist(), targets.flatten().tolist())
        axs[0].set_xlabel("Predictions")
        axs[0].set_ylabel("Targets")
        axs[1].plot(trainer.train_loss, label="Train")
        axs[1].plot(trainer.valid_loss, label="Validation")
        axs[1].legend()
        axs[1].set_ylabel("Loss")
        axs[1].set_xlabel("Epoch")
        axs[1].set_title("Training Loss")
        fig.tight_layout()



# %% [markdown]
# # Part 4: Multi-head Self Attention (0.9 points)
# 
# Now we will extend this problem to test whether a multi-head attention mechanism can learn to perform **different operations** on the **same sequence** but with **different marked positions**.
# 
# In the multi-dimensional problem, the model is given a sequence of 4D vectors:
# 
# |            | Pos 0 | Pos 1 | Pos 2 | Pos 3 | Pos 4 | ... | Pos 49 |
# |------------|-------|-------|-------|-------|-------|-----|--------|
# | **Values**     | 0.5   | -0.7  | 0.3   | 0.1   | -0.2  | ... | 0.2    |
# | **Add markers**    | 0     | 0     | 1     | 0     | 0     | ... | 1      |
# | **Mult markers**   | 1     | 0     | 0     | 0     | 1     | ... | 0      |
# | **Avg markers**    | 0     | 1     | 0     | 1     | 0     | ... | 0      |
# 
# Where:
# - **Dimension 0 (Values)**: Random numbers in [-1, 1] - **shared by all operations**
# - **Dimension 1 (Add markers)**: Marks 2 positions for the addition operation
# - **Dimension 2 (Mult markers)**: Marks 2 different positions for the multiplication operation  
# - **Dimension 3 (Avg markers)**: Marks 2 different positions for the averaging operation
# 
# The model must compute three separate targets:
# 1. **Addition**: Sum of values at positions marked in dimension 1
#    - Example: Values at positions 2 and 49 → `0.3 + 0.2 = 0.5`
# 2. **Multiplication**: Product of values at positions marked in dimension 2
#    - Example: Values at positions 0 and 4 → `0.5 × (-0.2) = -0.1`
# 3. **Averaging**: Mean of values at positions marked in dimension 3
#    - Example: Values at positions 1 and 3 → `(-0.7 + 0.1) / 2 = -0.3`
# 
# **Final target**: Average of the three operation results
# 
# NOTE: get the validation loss of the trainer to be <= 0.004

# %%
class MultiHeadScaledDotProductAttention(nn.Module):
    """
    Simple Multi-Head Scaled Dot-Product Attention.

    Each head has its own learnable query parameter.
    All heads share the same keys and values (the input).
    """
    def __init__(self, hidden_dim: int,  num_heads: int = 3):
        """
        num_heads: Number of attention heads (number of different queries)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.scale = np.sqrt(hidden_dim)

        ##########################################
        ## TODO: Initialize query parameters - one per head!
        # Hint: Shape: (num_heads, hidden_dim, 1)
        self.queries = nn.Parameter(torch.empty(self.num_heads, self.hidden_dim, 1))
        # Aggregate all heads back to hidden_dim:
        # should be a parameter
        self.head_aggregator = nn.Parameter(torch.empty(self.hidden_dim, self.num_heads * self.hidden_dim))
        nn.init.xavier_uniform_(self.queries)
        nn.init.xavier_uniform_(self.head_aggregator)
        ##########################################

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                values: Optional[torch.Tensor] = None):
        """
        Args:
            x: Input tensor (keys) of shape (batch_size, seq_len, hidden_dim)
            attention_mask: Optional mask of shape (batch_size, seq_len)
                          where True indicates positions to IGNORE
            values: Optional separate values tensor of shape (batch_size, seq_len, value_dim)
                   If None, use x as values (self-attention)
        """
        bs, seq_len, hidden_dim = x.shape
        # Use x as values if not provided (self-attention)
        if values is None:
            values = x
        ##########################################
        energies = torch.matmul(x.unsqueeze(1), self.queries).squeeze(-1) / self.scale
        if attention_mask is not None:
            mask = attention_mask.to(device=x.device, dtype=torch.bool).unsqueeze(1)
            energies = energies.masked_fill(mask, float("-inf"))
            # An entirely padded row has no context; avoid softmax(-inf, ...).
            energies = energies.masked_fill(mask.all(dim=-1, keepdim=True), 0.0)
        attention_weights = torch.softmax(energies, dim=-1)
        if attention_mask is not None:
            attention_weights = attention_weights.masked_fill(mask, 0.0)
        head_outputs = torch.einsum("bhs,bsd->bhd", attention_weights, values)
        res = torch.matmul(head_outputs.reshape(bs, -1), self.head_aggregator.T)
        ##########################################
        assert attention_weights.shape == (bs, self.num_heads, seq_len)
        return res, attention_weights

# %%
## don't change the following code
class MultiHeadAttentionNetwork(AttentionNetwork):
    """
    Complete network with attention pooling.
    Architecture: Dense -> Attention -> Dense -> Output
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        query_dim: int,
        output_dim: int,
        num_heads: int,
        attention_type: Literal["scaled_dot"] = "scaled_dot"
    ):
        super().__init__(input_dim, hidden_dim, query_dim, output_dim, attention_type)
        # Over-write the attention module
        self.attention_module = MultiHeadScaledDotProductAttention(hidden_dim, num_heads)

# %%
## don't change the following code

PADDING_ID = 100
NUM_SAMPLES = 1000
MAX_SEQ_LEN = 50

class MultiDimSequenceData(SequenceData):
    def __init__(
        self,
        num_samples: int = NUM_SAMPLES,
        max_seq_len: int = MAX_SEQ_LEN,
        padding_id: int = PADDING_ID,
        k: int = 2,
        variable_len: bool = False,
    ) -> None:
        """
        Args:
            k: Number of positions to mark
            variable_len: If True, generate sequences of random length between k and max_seq_len
        """
        super().__init__()
        self.padding_id = padding_id
        self.k = k
        self.max_seq_len = max_seq_len
        data = []
        for _ in range(num_samples):
            sequence_length=random.randint(k, MAX_SEQ_LEN)
            sequence = np.zeros((sequence_length, 4))
            # input values
            sequence[:, 0] = np.random.uniform(-1, 1, sequence_length)
            targets = []
            for ind, problem_type in enumerate(["add", "multiply", "average"], 1):
                random_indices = np.random.choice(sequence_length, size=k, replace=False)
                sequence[random_indices, ind] = 1
                marked_values = sequence[random_indices, 0]
                if problem_type == "add":
                    target = marked_values.sum()
                elif problem_type == "multiply":
                    target = marked_values.prod()
                elif problem_type == "average":
                    target = marked_values.mean()
                targets.append(target)
            x = torch.tensor(sequence, dtype=torch.float32)
            y = torch.tensor([np.mean(targets)], dtype=torch.float32)
            data.append((x, y))
        self.X = [d[0] for d in data]
        self.y = [d[1] for d in data]

# %%
multi_default_args = {
    "sequence_length": 50,
    "num_samples": 1000,
    "k": 16,
    "print_every": 10
}
multi_args = {
    "batch_size": 2,
    "num_epochs": 15,
    "lr": 0.003,
    "hidden_dim": 64,
    "query_dim": 32,
    "input_dim": 4,
    "output_dim": 1,
    "gradient_clip_val": 1.0,
    "num_heads": 3
}
if __name__ == "__main__":
    set_seed()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Configuration
    attention_type = "scaled_dot"

    # Create dataset
    data = MultiDimSequenceData(
        num_samples=multi_default_args["num_samples"],
        max_seq_len=multi_default_args["sequence_length"],
        k=multi_default_args["k"],
        variable_len=True
    )

    # Create model with specified attention type
    model = MultiHeadAttentionNetwork(
        input_dim=multi_args["input_dim"],
        hidden_dim=multi_args["hidden_dim"],
        query_dim=multi_args["query_dim"],
        output_dim=multi_args["output_dim"],
        num_heads=multi_args["num_heads"],
        attention_type=attention_type
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=multi_args["lr"])

    # Create trainer
    trainer = Trainer(
        batch_size=multi_args["batch_size"],
        max_epochs=multi_args["num_epochs"],
        gradient_clip_val=multi_args["gradient_clip_val"],
        device=device
    )

    trainer.fit(model, data, optimizer)

    tr, val = trainer.get_dataloader(data)
    preds, targets, avg_loss = trainer.predict(model, val)
    print(f"Held-out MSE: {avg_loss:.8f}")
    fig, axs = plt.subplots(1, 2, figsize=(6, 3))
    fig.suptitle(attention_type)
    axs[0].scatter(preds.flatten().tolist(), targets.flatten().tolist())
    axs[0].set_xlabel("Predictions")
    axs[0].set_ylabel("Targets")
    axs[1].plot(trainer.train_loss, label="Train")
    axs[1].plot(trainer.valid_loss, label="Validation")
    axs[1].legend()
    axs[1].set_ylabel("Loss")
    axs[1].set_xlabel("Epoch")
    axs[1].set_title("Training Loss")
    fig.tight_layout()


"""
# Collaboration / External Help
Disclose any help you used (LLM usage, blogs, search, Github links, etc) and collaborations with your classmates. If you  completed the homework on your own, you can leave this part empty.

> LLM assistance used
"""



