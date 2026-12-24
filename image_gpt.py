# Here is where the transformer will go
import torch
import torch.nn as nn
import torch.nn.functional as F
from data_processor import get_batch
# TODO: Add docstrings to every function and class. 
# For every component I create from now on, the constructor provides the tools/ machinery and the forward function guides the input through the structure

# Length of embeddings/ feature size for every embedding 
embedding_length = 64
drop_prob = 0.0
block_size = 128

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
        tril = torch.tril(torch.ones(T, T))
        # Applying the causal mask
        similarity_matrix = similarity_matrix.masked_fill(tril==0, float('-inf'))
        similarity_matrix = F.softmax(similarity_matrix, dim=-1)
        similarity_matrix = self.dropout(similarity_matrix) # Dropout after softmax
        v = self.value(x)
        # Use similarity score as weights. The value vector decides WHAT information gets passed on. 
        output = similarity_matrix @ v

        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, number_heads, head_size):
        super().__init__()
        # Gonna be a list of the heads in a block.
        # We use ModuleList because these aren't just random objects in a list. These are neural network components belonging to my model. Track them accordingly.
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

class Block(nn.Module):
    def __init__(self):
        pass
        
    def forward(self, x):
        pass
# GOAL: previous pixel tokens -> probability distribution for next pixel token
class ImageGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # this will be learned
        self.token_embedding_table = nn.Embedding(vocab_size, 64) # 64 is the size of the embedding for each token at the moment.  dmodel

    def forward(self, idx, targets=None): #xb becomes idx eventually
        token_embedding = self.token_embedding_table(idx)

        return token_embedding     


xb, yb = get_batch("train")
model = ImageGPT(vocab_size=256)
out = model(xb)
print(out.shape)