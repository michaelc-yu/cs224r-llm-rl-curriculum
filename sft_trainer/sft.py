"""Starter SFT training entrypoint for the class project.

This file is intentionally incomplete. Students are expected to implement
`train(...)` while reusing the data/model setup provided here.
"""

import sys
from pathlib import Path

# Allow `python sft_trainer/sft.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from sft_trainer.sft_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm
# os.environ['WANDB_MODE'] = 'offline'

def get_model(model_name, device='cuda', use_gradient_checkpointing=True):
    """Load policy model + tokenizer for SFT training."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Enable gradient checkpointing to reduce memory (trades compute for memory)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")
    
    model.train()
    return model, tokenizer

def clear_cache(model):
    """Best-effort GPU/CPU cache cleanup between heavy steps."""
    torch.cuda.empty_cache()
    gc.collect()

def save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir):
    """Save model/tokenizer plus optimizer/scheduler states."""
    os.makedirs(output_dir, exist_ok=True)

    model_dir = os.path.join(output_dir, 'model')
    os.makedirs(model_dir, exist_ok=True)

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Model and tokenizer saved to {model_dir}")

    torch.save({
        'scheduler': scheduler.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, os.path.join(output_dir, 'train_states.pth'))
    print(f"Model saved to {output_dir}")

def compute_loss(model, batch):
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)
    is_response_token = batch["is_response_token"].to(model.device)

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logits = logits[:, :-1]
    targets = input_ids[:, 1:]
    mask = (is_response_token[:, 1:] * attention_mask[:, 1:]).bool()
    if not mask.any():
        # no response tokens in this batch; return a zero loss
        return logits.sum() * 0.0
    return F.cross_entropy(logits[mask].float(), targets[mask])


@torch.no_grad()
def evaluate(model, dataloader, max_batches=None):
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i, batch in enumerate(dataloader):
        if max_batches is not None and i >= max_batches:
            break
        n_tokens = (batch["is_response_token"][:, 1:] * batch["attention_mask"][:, 1:]).sum().item()
        if n_tokens == 0:
            continue
        loss = compute_loss(model, batch)
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    if was_training:
        model.train()
    return total_loss / max(total_tokens, 1)

def train(
    model, 
    tokenizer, 
    train_dataloader, 
    test_dataloader, 
    optimizer, 
    scheduler, 
    num_epochs, 
    device='cuda', 
    save_model=1, 
    output_dir='sft_model', 
    gradient_accumulation_steps=1, 
    gradient_clipping=1.0,
    eval_every=100,
    max_eval_batches=None,
    max_steps=-1,
):
    global_step = 0
    for epoch in range(num_epochs):
        if max_steps > 0 and global_step >= max_steps:
            break
        optimizer.zero_grad()
        accum_loss = 0.0
        for micro_step, batch in enumerate(tqdm.tqdm(train_dataloader, desc=f"epoch {epoch}")):
            loss = compute_loss(model, batch)
            (loss / gradient_accumulation_steps).backward()
            accum_loss += loss.item() / gradient_accumulation_steps

            if (micro_step + 1) % gradient_accumulation_steps == 0:
                if gradient_clipping is not None and gradient_clipping > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                else:
                    # max_norm=inf just measures the norm without clipping.
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                wandb.log({
                    "train/loss": accum_loss,
                    "train/grad_norm": grad_norm.item(),
                    "train/lr": scheduler.get_last_lr()[0],
                    "epoch": epoch,
                }, step=global_step)
                accum_loss = 0.0

                if eval_every and global_step % eval_every == 0:
                    eval_loss = evaluate(model, test_dataloader, max_eval_batches)
                    wandb.log({"eval/loss": eval_loss}, step=global_step)
                    tqdm.tqdm.write(f"step {global_step}: eval/loss={eval_loss:.4f}")
                    clear_cache(model)

                if max_steps > 0 and global_step >= max_steps:
                    break

    eval_loss = evaluate(model, test_dataloader, max_eval_batches if max_steps > 0 else None)
    wandb.log({"eval/loss_final": eval_loss}, step=global_step)
    print(f"Final eval/loss={eval_loss:.4f}")

    if save_model:
        save_checkpoint(model=model, tokenizer=tokenizer, optimizer=optimizer, scheduler=scheduler, output_dir=output_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--dataset_name', type=str, default='Asap7772/cog_behav_all_strategies')
    parser.add_argument('--output_dir', type=str, default='sft_model')
    parser.add_argument('--max_prompt_length', type=int, default=512)
    parser.add_argument('--max_response_length', type=int, default=1024)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--num_epochs', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=5e-6)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_ratio', type=float, default=0.05)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--wandb_project', type=str, default='sft_default_project')
    parser.add_argument('--wandb_name', type=str, default='test')
    parser.add_argument('--save_model', type=int, default=1)
    parser.add_argument('--gradient_checkpointing', type=int, default=1)
    parser.add_argument('--gradient_clipping', type=float, default=1.0)
    parser.add_argument('--eval_every', type=int, default=100, help='optimizer steps between evals')
    parser.add_argument('--max_eval_batches', type=int, default=None, help='cap on test batches per periodic eval')
    parser.add_argument('--max_steps', type=int, default=-1, help='stop after this many optimizer steps')
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer = get_model(args.model_name, args.device, use_gradient_checkpointing=args.gradient_checkpointing)

    dataloaders = get_dataloaders(
        dataset_name=args.dataset_name, 
        tokenizer=tokenizer, 
        max_prompt_length=args.max_prompt_length, 
        max_response_length=args.max_response_length, 
        batch_size=args.batch_size, 
        splits=['train', 'test'],
        pin_memory=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    train_dataloader, test_dataloader = dataloaders['train'], dataloaders['test']
    # Scheduler steps happen only after an optimizer step, so account for
    # gradient accumulation when estimating total training steps.
    num_steps = len(train_dataloader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(num_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps)

    full_output_dir = os.path.join(args.output_dir, args.wandb_project, args.wandb_name)
    os.makedirs(full_output_dir, exist_ok=True)

    train(
        model, 
        tokenizer, 
        train_dataloader, 
        test_dataloader, 
        optimizer, 
        scheduler, 
        args.num_epochs, 
        args.device, 
        args.save_model, 
        full_output_dir, 
        args.gradient_accumulation_steps, 
        args.gradient_clipping,
        args.eval_every,
        args.max_eval_batches,
        args.max_steps,
    )

if __name__ == "__main__":
    main()
