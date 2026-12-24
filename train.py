# take a batch, run it through the model, calculate loss, backpropagate, update weights, repeat.
from data_processor import get_batch
from image_gpt import ImageGPT

# xb, yb = get_batch('train')
# model = ImageGPT(vocab_size=256)