
import numpy as np
import onnxruntime as ort

ort.preload_dlls(directory="")

session = ort.InferenceSession(
    "best.onnx",
    providers=[
        "CUDAExecutionProvider",
        "CPUExecutionProvider"
    ]
)

print("Providers:", session.get_providers())

for inp in session.get_inputs():
    print("\nINPUT:")
    print("Name:", inp.name)
    print("Shape:", inp.shape)
    print("Type:", inp.type)

inp = session.get_inputs()[0]

x = np.zeros(
    [1, 3, 640, 640],
    dtype=np.float32
)

outputs = session.run(None, {inp.name: x})

for i, (meta, output) in enumerate(
    zip(session.get_outputs(), outputs)
):
    print(f"\nOUTPUT {i}")
    print("Name:", meta.name)
    print("Shape:", output.shape)
    print("Type:", output.dtype)
    print("Minimum:", float(output.min()))
    print("Maximum:", float(output.max()))
