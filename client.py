import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import np_to_triton_dtype

MODEL = "resnet18_onnx"
URL = "localhost:8000"

client = httpclient.InferenceServerClient(URL)

# Random NCHW input (batch=1)
x = np.random.randn(1, 3, 224, 224).astype(np.float32)

inp = httpclient.InferInput("INPUT_BATCH_OF_IMAGES", x.shape, np_to_triton_dtype(x.dtype))
inp.set_data_from_numpy(x)

out = httpclient.InferRequestedOutput("OUTPUT_BATCH_OF_PREDICTIONS")

resp = client.infer(MODEL, inputs=[inp], outputs=[out])
y = resp.as_numpy("OUTPUT_BATCH_OF_PREDICTIONS")

print("Output shape:", y.shape)          # (1, 1000)
print("Top-5 class ids:", np.argsort(-y[0])[:5])