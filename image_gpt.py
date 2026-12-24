# Here is where the transformer will go
import torch
import torch.nn as nn
from data_processor import get_batch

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