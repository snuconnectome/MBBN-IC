# MBBN-IC: Instance Contrastive Loss for Multi-Band Brain Network Transformers

Code for: Instance Contrastive Loss Improves Subject-Level Representation in Multi-Band Brain Network Transformers: A Scaling Analysis

## Overview

Instance Contrastive (IC) loss is an InfoNCE-based auxiliary objective that pulls together embeddings from the same subject and pushes apart embeddings from different subjects.

## Structure

- model/ - Core MBBN Transformer, IC loss, training pipeline
- data_preprocess/ - DataLoaders and dataset classes
- analysis/ - Statistical validation, report generation, visualization
- results/ - Experimental results (JSON)
- figures/ - Paper figures
- scripts/ - SLURM experiment launch scripts

## Install

pip install -r requirements.txt

## Usage

Training: cd model && python main.py --ic_lambda 0.05
Stats: python analysis/statistical_validation.py
Figures: python analysis/generate_report.py

## License

MIT
