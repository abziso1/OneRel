import config
import framework
import argparse
import models
import os
import torch
import numpy as np
import random

def main():
    print("Starting OneRel training script...")
    
    # Set device based on availability: CUDA > MPS > CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon) for training")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        print("Using CUDA for training")
    else:
        device = torch.device("cpu")
        print("Using CPU for training")

    # Set random seeds for reproducibility
    seed = 2179
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == 'cuda':
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='OneRel', help='name of the model')
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--dropout_prob', type=float, default=0.2)
    parser.add_argument('--entity_pair_dropout', type=float, default=0.1)
    parser.add_argument('--multi_gpu', type=bool, default=False)
    parser.add_argument('--dataset', type=str, default='NYT')
    parser.add_argument('--batch_size', type=int, default=6)
    parser.add_argument('--max_epoch', type=int, default=200)
    parser.add_argument('--test_epoch', type=int, default=1)
    parser.add_argument('--train_prefix', type=str, default='train_triples')
    parser.add_argument('--dev_prefix', type=str, default='dev_triples')
    parser.add_argument('--test_prefix', type=str, default='test_triples')
    parser.add_argument('--max_len', type=int, default=100)
    parser.add_argument('--bert_max_len', type=int, default=200)
    parser.add_argument('--rel_num', type=int, default=24)
    parser.add_argument('--period', type=int, default=100)
    parser.add_argument('--debug', type=bool, default=False)
    args = parser.parse_args()

    # Set device in args for framework to use
    args.device = device

    print("Creating configuration...")
    con = config.Config(args)

    print("Initializing framework...")
    fw = framework.Framework(con)

    model = {
        'OneRel': models.RelModel
    }

    print("Starting training...")
    fw.train(model[args.model_name])
    print("Training completed.")

if __name__ == '__main__':
    main()