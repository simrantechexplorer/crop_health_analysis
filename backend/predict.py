import torch
from torchvision import transforms
from PIL import Image

from model import CropDiseaseCNN

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load checkpoint
CHECKPOINT_PATH = r"C:\Users\simra\models\best_crop_model.pth"

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

# Get class names and image size
class_names = checkpoint["class_names"]
num_classes = checkpoint["num_classes"]
image_size = checkpoint["image_size"]

# Initialize model
model = CropDiseaseCNN(num_classes=num_classes)

# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

model.to(device)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor()
])

def predict_image(image):

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim=1
        )

    predicted_class = class_names[predicted.item()]

    confidence_score = confidence.item() * 100

    return {
        "prediction": predicted_class,
        "confidence": round(confidence_score, 2)
    }