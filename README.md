
# Reproducing Ridge Experiments

## 1. Directory Setup
Please create the required directories for datasets and experimental outputs:
```bash
mkdir -p data results
```

## 2. Dataset
The video dataset used in Ridge is inherited from prior work and is publicly available. It can be accessed at [<u>this repository</u>](https://github.com/stanford-futuredata/blazeit).

## 3. Pre-computed Data
Oracle labels are obtained by executing Mask R-CNN with a confidence threshold of 0.9. All oracle executions are performed on an NVIDIA GeForce RTX 3080 GPU.

Proxy results are generated using models proposed in prior work. These models are executed on the same NVIDIA GeForce RTX 3080 GPU to ensure a consistent hardware environment. The proxy models are available at [<u>this repository</u>](https://github.com/everest-project/everest).




To facilitate full reproducibility, we provide all data required to reproduce the experimental results, including pre-computed labels in `.csv` format as well as intermediate experimental data, such as the measured execution speed of Mask R-CNN on the target hardware. These artifacts are available at [<u>this link</u>](https://drive.google.com/drive/folders/1A8IJ5MdSwrjo5vejLzRHxXa3gMlnd6ph?usp=sharing). After downloading, please place all files under the `data/` directory.


## 4. Running the Experiments

Before running the experiments, ensure that the project root is included in the Python path:

```bash
export PYTHONPATH=src
```

The full set of experiments can then be executed using the following commands:
```bash
python -m ridge.runner --config configs/overall.yaml
python -m ridge.runner --config configs/latency_breakdown.yaml
python -m ridge.runner --config configs/progressive.yaml
python -m ridge.runner --config configs/sensitivity.yaml
python -m ridge.runner --config configs/proxy_corr.yaml
python -m ridge.runner --config configs/ablation.yaml
```
All experimental outputs will be generated under the `results/` directory.





