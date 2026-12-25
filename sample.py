model = ImageGPT(vocab_size=266)

model.load_state_dict(
    torch.load("image_gpt_v1.pth", map_location="cpu", weights_only=True)
)

model.eval()