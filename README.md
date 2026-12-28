# How small can a particle-jet classifier get?

A neural network sorts simulated LHC jets into five types. This project shrinks it and measures what that costs, with 15 models, 5 random seeds and 830,000 jets.

**[See the results](https://alinoor4.github.io/jet-tagging-latency/)** · [Full guide (PDF)](https://alinoor4.github.io/jet-tagging-latency/jet-tagging-latency-guide.pdf)

[![Accuracy against size for 13 neural networks](docs/assets/accuracy-vs-size.svg)](https://alinoor4.github.io/jet-tagging-latency/)

- **Size:** a 525-byte network reaches 75.97% accuracy, 0.96 points below the best one, which is 33.4× its size.
- **Jet types:** gluon and W jets lose the most recall. Top and Z jets lose the most background rejection.
- **Calibration:** small networks stay well calibrated. With 4-bit weights, the large network's calibration error is 3.5× the original. With 90% of its weights removed, it is 2.8×.

## Run it

```bash
git clone https://github.com/alinoor4/jet-tagging-latency.git
cd jet-tagging-latency
./scripts/run_all.sh
```

Needs bash and [uv](https://docs.astral.sh/uv/). The script sets up Python 3.11, runs the tests, downloads the data, trains every model and writes `results/`. After that, `python scripts/build_docs.py` rebuilds the page.

The code is in `src/` and the tests are in `tests/`.

Data: [OpenML 42468](https://api.openml.org/d/42468). Quantization-aware training: [PQuantML](https://github.com/cern-nextgen/PQuantML) from CERN. [MIT License](LICENSE).
