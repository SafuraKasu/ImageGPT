import torch
import torch.nn as nn
from image_gpt import ImageGPT # Can import class too.
import matplotlib.pyplot as plt

# TODO: Edge case handling!!
model = ImageGPT(vocab_size=266)

model.load_state_dict(
    torch.load("image_gpt_v1.pth", map_location="cpu", weights_only=True)
)

model.eval()

# Creating a class dictionary for Fashion-MNIST
class_tokens = {
    "t-shirt": 256,
    "trouser": 257,
    "pullover": 258,
    "dress": 259,
    "coat": 260,
    "sandal": 261,
    "shirt": 262,
    "sneaker": 263,
    "bag": 264,
    "ankle boot": 265
}

# Asking the user for input
user_prompt = input("What do you want to generate? ").lower()
class_to_be_generated = class_tokens[user_prompt]
print(f"Generating {user_prompt}...")

# My model expects a 2D tensor of [B,T]
idx = torch.tensor([[class_to_be_generated]], dtype=torch.long)

with torch.no_grad():
    generated = model.generate(idx, max_new_tokens=784)

# SPLICING SAFURA KASU!!!
final_image = generated[:, 1:].reshape(28, 28)

plt.imshow(final_image, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.show()