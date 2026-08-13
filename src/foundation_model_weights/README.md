# Foundation Model Weights

Place already-downloaded foundation-model files here when your inference code needs a local encoder/feature extractor.

The Docker image must work offline. Do not rely on Hugging Face Hub or any other runtime network download.

Allowed filenames:

- `model.safetensors`
- `pytorch_model.bin`
- `checkpoint.pth`

Keep paths relative to `src/foundation_model_weights` in `src/inference.py` so the Docker image is self-contained.

## Files in this submission

Two frozen ViT encoders back the ensemble. Each is a plain timm state-dict
(no key prefixes), loaded with `pretrained=False` + `load_state_dict` — no
Hugging Face Hub call at runtime.

| File | Foundation model | timm architecture | HF source | size |
|------|------------------|-------------------|-----------|------|
| `model.safetensors` | **Virchow2** | `vit_huge_patch14_224` (reg_tokens=4, SwiGLU, SiLU) | `paige-ai/Virchow2` | 2.5 GB |
| `pytorch_model.bin`  | **UNI2-h**   | `vit_giant_patch14_224` (reg_tokens=8, SwiGLU, SiLU) | `MahmoodLab/UNI2-h` | 2.7 GB |

Loaded in `src/model/virchow2_peft.py` and `src/model/uni2_peft.py` respectively.
