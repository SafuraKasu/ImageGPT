# Here is where the transformer will go
import torch
import torch.nn as nn
import torch.nn.functional as F
from data_processor import get_batch
# TODO: Add docstrings to every function and class, study specific structure of the network, follow through with dimensions, register_buffer, understand head concatenation line syntax. Observe idx and x, Understand the generate function of the block class, idx.device?
# For every component I create from now on, the constructor provides the tools/ machinery and the forward function guides the input through the structure

learning_rate = 1e-3
# Length of embeddings/ feature size for every embedding 
embedding_length = 64 # 64 is the size of the embedding for each token at the moment. dmodel
drop_prob = 0.0
block_size = 128
number_heads = 4
number_layers = 4 # Determines how many transformer blocks we have. 

class Head(nn.Module):
    def __init__(self, head_size): # Head_size is dk
        super().__init__()
        #Creating the learnable weight matrices. 
        self.Wq = nn.Linear(embedding_length, head_size, bias=False)
        self.Wk = nn.Linear(embedding_length, head_size, bias=False)
        self.Wv = nn.Linear(embedding_length, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(drop_prob) # Not activating at the moment, but keeping for the future for purposes of regularization. 

    def forward(self, x):
        # Follow through as the dimensions change!! as they pass through the head.
        B,T,C = x.shape # batch_size, context_length, embedding_length
        # Obtain query and key projections. 
        q = self.Wq(x) 
        k = self.Wk(x)
        # Last dimension of q and k IS the head_size, our scaling factor, dk from the attention formula. 
        similarity_matrix =  q @ k.transpose(-2, -1)*k.shape[-1]**-0.5
        # Applying the causal mask
        similarity_matrix = similarity_matrix.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        similarity_matrix = F.softmax(similarity_matrix, dim=-1)
        similarity_matrix = self.dropout(similarity_matrix) # Dropout after softmax
        v = self.Wv(x)
        # Use similarity score as weights. The value vector decides WHAT information gets passed on. 
        output = similarity_matrix @ v

        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, number_heads, head_size):
        super().__init__()
        # Gonna be a list of the heads in a block.
        # We use ModuleList because these aren't just random objects in a list. These are neural network components belonging to my model. Track them accordingly.
        # The significance of using a list is also to allow parallel processing. 
        self.heads = nn.ModuleList([Head(head_size) for head in range(number_heads)]) # Creating a head object and appending to a list. 
        self.Wo = nn.Linear(embedding_length, embedding_length) # Output projection matrix
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x):
        # Concatenate outputs of the same tokens from each head. 
        output = torch.cat([head(x) for head in self.heads], dim=-1)
        output = self.Wo(output)
        output = self.dropout(output)

        return output

class MLP(nn.Module):
    def __init(self, embedding_length):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_length, 4 * embedding_length), nn.ReLU(),
            nn.Linear(4*embedding_length, embedding_length), nn.Dropout(drop_prob)
        )

    def forward(self, x):
        return self.network(x)

# Bringing the previous classes together as the machinery of a transformer block. 
class Block(nn.Module):
    def __init__(self, embedding_length, number_heads):
        super().__init__()
        head_size = embedding_length//number_heads
        self.self_attention = MultiHeadAttention(number_heads, head_size)
        self.feed_forward = MLP(embedding_length)
        self.layer_norm1 = nn.LayerNorm(embedding_length)
        self.layer_norm2 = nn.LayerNorm(embedding_length)
        
    def forward(self, x):
        x = self.layer_norm1(x)
        # Skip connection, adding input residual to the self attention output
        x = x + self.self_attention(x)
        x = self.layer_norm2(x)
        # Adding the input of the MLP to the output after MLP
        x = x + self.feed_forward(x)

        return x


# GOAL: previous pixel tokens -> probability distribution for next pixel token
class ImageGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # this will be learned
        self.token_embedding_table = nn.Embedding(vocab_size, embedding_length)
        # To add positional information
        self.position_embedding_table = nn.Embedding(block_size, embedding_length)
        # Creating transformer blocks as a sequential architecture using unpacking. We use nn.Sequential for Sequential processing.  
        self.blocks = nn.Sequential(*[Block(embedding_length, number_heads=number_heads) for layer in range(number_layers)])
        self.layer_norm_final = nn.LayerNorm(embedding_length)
        # Final prediction layer of the transformer, produces raw logits over the whole vocabulary.
        self.pixel_head = nn.Linear(embedding_length, vocab_size)
        

    def forward(self, idx, targets=None): #xb becomes idx eventually
        B, T = idx.shape
        token_embedding = self.token_embedding_table(idx)
        position_embedding = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = token_embedding + position_embedding
        x = self.blocks(x)
        x = self.layer_norm_final(x)
        logits = self.pixel_head(x)

        if targets is None:
            loss = None

        else:
            B,T,C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
            
        return logits, loss    

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx


xb, yb = get_batch("train")
model = ImageGPT(vocab_size=256)
logits, loss = model(xb)
print(logits.shape)
print(loss)