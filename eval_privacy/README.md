# 1) Create a conda environment for training models for the attack variants with various seeds

cd eval_privacy<br>
conda activate venv_LSTM-TrajGAN_original<br>  
conda env create -f environement.yml<br>


# 2) Run the MIATrajGAN.ipynb Notebook for step by step shadow training and threshold computation using mid-point (for LSTM-TrajGAN for instance) 

# 3) Run the shadow models (for LSTM-TrajGAN for instance) over multiple seeds

python eval_privacy/train_split_lstmtrajgan.py --seed 2023 && \
python eval_privacy/train_split_lstmtrajgan.py --seed 2024 && \
python eval_privacy/train_split_lstmtrajgan.py --seed 2025 && \
python eval_privacy/train_split_lstmtrajgan.py --seed 2026

# 3) Run the MIA_all_results.ipynb Notebook to reproduce the paper results over various seeds for the three variants of the attack (threshold computation using optimal threshold via the ROC )