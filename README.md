# SFT Text2SQL

Supervised fine-tuning of **Qwen2.5-7B-Instruct** on the **Spider** text-to-SQL dataset.

## Project layout

After setup, the project looks like this:

```
sft_text2sql/
├── data/                       # Spider dataset (flattened from spider_data.zip)
├── models/
│   └── Qwen2.5-7B-Instruct/    # base model weights
├── dataset/                    # dataset loading / processing code
├── evaluate/                   # evaluation scripts
├── utils/                      # shared utility functions
├── demo.py                     # quick demo / inference entry point
├── inference_SQL.ipynb         # inference notebook
├── pre_test.ipynb              # pre-training test / sanity checks
├── pre_train.ipynb             # pre-training notebook
├── qwen2_SQL.ipynb             # Qwen2.5 SFT for text-to-SQL
├── qwen2_table.ipynb           # Qwen2.5 SFT for table understanding
├── requirements.txt
├── setup.sh
└── README.md
```

## Prerequisites

- Linux with an NVIDIA GPU, driver supporting CUDA 12.8 (>= 550.x)
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda installed
- `wget`, `unzip`
- A Hugging Face account/token if `Qwen/Qwen2.5-7B-Instruct` requires auth
  (`huggingface-cli login`)

## Set up

```bash
# Download + extract Spider data
wget -O spider_data.zip "$SPIDER_URL"
unzip -oq spider_data.zip -d .
mv spider_data/spider_data data
rm -rf spider_data

# Download the base model
mkdir -p models
pip install -U "huggingface_hub[cli]"
huggingface-cli download Qwen/Qwen2.5-7B-Instruct \
  --local-dir models/Qwen2.5-7B-Instruct \
  --local-dir-use-symlinks False

# Create the conda environment
conda create -n sft_text2sql python=3.10 -y
conda activate sft_text2sql
conda install -y -c nvidia/label/cuda-12.8.0 cuda-toolkit

# Install dependencies
pip install -r requirements.txt
```

## Training model

Use these files:

```bash
qwen2_table.ipynb
pre_train.ipynb
pre_test.ipynb
```

Run python files:

```bash
cd utils
python train_SQL.py
python test_SQL.py
python generate_train_dataset.py
python generate_test_dataset.py
cd ..
```

Continue on:

```bash
qwen2_SQL.ipynb
inference_SQL.ipynb
```

## Evaluate

```bash
cd evaluate
python evaluation_spider.py
cd ..
```

## Demo

```bash
python demo.py
```

## Notes

- If the Hugging Face model is gated, run `huggingface-cli login` first and
  accept the model's license on its Hugging Face page.
- `nvidia/label/cuda-12.8.0` installs the CUDA toolkit *inside* the conda env;
  your system NVIDIA driver still needs to support CUDA 12.8 (driver >= 550.x).
