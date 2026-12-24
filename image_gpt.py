# Here is where the transformer will go
import torch
import torch.nn as nn
import torch.nn.functional as F
from data_processor import get_batch
# For every component I create from now on, the constructor provides the tools/ machinery and the forward function guides the input through the structure
# These aren't just random objects in a list. These are neural network components belonging to my model. Track them accordingly.

# Length of embeddings/ feature size for every embedding 
embedding_length = 64
drop_percentage = 0.0

class Head():
    def __init__(self, head_size): # Head_size is dk
        super().__init__()
        #Creating the learnable weight matrices. 
        self.Wq = nn.Linear(embedding_length, head_size, bias=False)
        self.Wk = nn.Linear(embedding_length, head_size, bias=False)
        self.Wv = nn.Linear(embedding_length, head_size, bias=False)

        self.dropout = nn.Dropout(drop_percentage) # Not activating at the moment, but keeping for the future for purposes of regularization. 

    def forward(self, x, head_size):
        B,T,C = x.shape # batch_size, context_length, embedding_length
        # Obtain query and key projections. 
        q = self.query(x) 
        k = self.key(x)
        similarity_matrix =  q @ k.transpose(-2, -1)*head_size**-0.5
        tril = torch.tril(torch.ones(T, T))
        # Applying the causal mask
        similarity_matrix = similarity_matrix.masked_fill(tril==0, float('-inf'))
        similarity_matrix = F.softmax(similarity_matrix, dim=-1)
        similarity_matrix = self.dropout(similarity_matrix) # Dropout after softmax
        v = self.value(x)
        # Use similarity score as weights. The value vector decides WHAT information gets passed on. 
        output = similarity_matrix @ v

        return output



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