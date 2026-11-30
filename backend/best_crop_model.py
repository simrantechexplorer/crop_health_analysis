import torch
from model import CropDiseaseCNN

# Check device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Checkpoint path
MODEL_PATH = r"C:\Users\simra\models\best_crop_model.pth"

# Check file exists
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model checkpoint not found!")

# Load checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

# Get model information
num_classes = checkpoint["num_classes"]
class_names = checkpoint["class_names"]

# Initialize architecture
model = CropDiseaseCNN(num_classes=num_classes)

# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

# Move model to device
model.to(device)

# Evaluation mode
model.eval()

print("Model loaded successfully!")
print("Number of classes:", num_classes)
print("Device:", device)