"""Measure token-level surprise and inspect ranked GPT-2 continuations."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def perplexity(logits, ids):
    if ids.shape[1] < 2:
        raise ValueError('Perplexity requires at least two tokens.')
    losses = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:])
    return losses.exp().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text')
    parser.add_argument('--model', default='openai-community/gpt2')
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()
    ids = tokenizer(args.text, return_tensors='pt').input_ids
    if not 2 <= ids.shape[1] <= model.config.n_positions:
        parser.error(f'Provide between 2 and {model.config.n_positions} tokens.')
    with torch.inference_mode():
        logits = model(ids).logits
        print(f'Perplexity over {ids.shape[1]-1} predicted tokens: {perplexity(logits,ids):.3f}')
        probabilities, indices = logits[0, -1].softmax(-1).topk(30)
        year = None
        for rank, (probability, index) in enumerate(zip(probabilities, indices), start=1):
            token = tokenizer.decode([index.item()])
            if rank <= 5:
                print(f'{rank:2}  {probability.item():.3%}  {token!r}')
            if year is None and len(token.strip()) == 4 and token.strip().isascii() and token.strip().isdigit():
                year = (token.strip(), rank)
        print('Four-digit continuation in top 30:', year)


if __name__ == '__main__':
    main()
