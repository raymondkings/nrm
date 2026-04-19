import torch
from nrm.model.mlp import MLP

# Load model
model = MLP(
    encoder_config={"dim_encoding": 128},
    decoder_config={}
)

state_dict = torch.load(
    "nrm/model/13-ethereal-eon/checkpoint.pth",
    map_location="cpu"
)
model.load_state_dict(state_dict)
model.eval()

print(f"Model loaded! Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Quick test inference
# morph: batch of morphologies, each is a sequence of n tokens of 3 DH params [alpha, a, d]
# pose: batch of 9D vectors [3D translation + 6D rotation]
dummy_morph = torch.randn(1, 6, 3)  # 1 robot, 6 joints, 3 DH params each
dummy_pose = torch.randn(1, 9)       # 1 pose (3D pos + 6D rotation repr)

with torch.no_grad():
    logit = model.predict(dummy_morph, dummy_pose)
    reachable_prob = torch.sigmoid(logit)

print(f"Reachability probability: {reachable_prob.item():.4f}")