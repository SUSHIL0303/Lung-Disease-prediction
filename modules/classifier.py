import torch
import torch.nn as nn
import torchvision.models as models

# ======================================================
# DISEASE LABELS (EDIT IF NEEDED)
# ======================================================
disease_list = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia"
]

# ======================================================
# DEVICE SETUP
# ======================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ======================================================
# MODEL LOADING FUNCTION
# ======================================================
def load_model(model_path="model/densenet121.pth"):
    model = models.densenet121(pretrained=True)

    num_features = model.classifier.in_features

    model.classifier = nn.Sequential(
        nn.Linear(num_features, 14),
        nn.Sigmoid()
    )

    # Load trained weights
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully")
    except Exception as e:
        print("Warning: Could not load trained weights:", e)

    model = model.to(device)
    model.eval()

    return model


# ======================================================
# PREDICTION FUNCTION
# ======================================================
def predict(image_tensor, model):
    """
    image_tensor: torch tensor (3, 224, 224)
    """
    image_tensor = image_tensor.unsqueeze(0).to(device)  # add batch dim

    with torch.no_grad():
        outputs = model(image_tensor)

    probs = outputs.squeeze().cpu().numpy()

    return probs