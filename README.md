# Post Training and Fine-tuning methods

- Facing issue training loss and validation loss need to write stochastic rounding for bf16 to train on local 8GB VRAM
- Still val loss rose so reduct lr to 3e-5 and implemented Gradient accumulation in training now val loss reduced from 1.75 to 1.5 still it is too high but on RTX 4060 not possible to run batche with more example.

