import torch
import torchvision.models as models

# ResNet-18 pretrained on ImageNet
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.eval()

# Dummy input: NCHW = (batch, channels, height, width)
dummy = torch.randn(1, 3, 224, 224)

# Export to ONNX
torch.onnx.export(
    model,
    dummy,
    "model_repo/resnet18_onnx/1/model.onnx",
    input_names=["INPUT__0"],
    output_names=["OUTPUT__0"],
    opset_version=17,
    dynamic_axes={
        "INPUT__0": {0: "BATCH"},
        "OUTPUT__0": {0: "BATCH"},
    },
)

print("Saved: model_repo/resnet18_onnx/1/model.onnx")
