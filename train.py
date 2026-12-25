# take a batch, run it through the model, calculate loss, backpropagate, update weights, repeat.
# TODO: GO THROUGH 
import torch
import torch.nn as nn
from data_processor import get_batch
from image_gpt import ImageGPT # Can import class too.

batch_size = 4
learning_rate = 1e-3
max_iters = 500
eval_interval = 100
eval_iters = 20

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

model = ImageGPT(vocab_size=266)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for step in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if step % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "image_gpt_v1.pth")
#Later I wanna save my checkpoints

