# CAI - C AI Inference

A minimal C interface for running TensorFlow SavedModel inference. This repo strips away the surrounding tooling and keeps only the core TensorFlow C API inference code plus a sample dataset.

## Files

- `src/inference.c` - C code that loads a SavedModel and runs prediction
- `header/inference.h` - header with TensorFlow C API include
- `sample_data.csv` - example input data
- `index.html` - old school landing page explaining the project

## Build

You need the TensorFlow C library installed and `LIBRARY_PATH` / `C_INCLUDE_PATH` set.

```bash
make
./cai_infer
```

## Future expansion

See `future-expansion.md`.
