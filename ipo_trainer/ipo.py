"""Starter IPO training entrypoint for the class project.

This script wires model loading, data loading, and optimizer setup.
Students are expected to implement `train(...)` for the IPO objective.
"""

import sys
from pathlib import Path

# Allow `python ipo_trainer/ipo.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from ipo_trainer.ipo_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm
import copy
# os.environ['WANDB_MODE'] = 'offline'

def get_model(model_name, device, use_gradient_checkpointing=True):
    """Load trainable policy model and frozen reference model."""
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

    # IPO compares policy preferences to a fixed baseline policy.
    reference_model = copy.deepcopy(model)
    for param in reference_model.parameters():
        param.requires_grad = False
    reference_model.eval()
    return model, tokenizer, reference_model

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

def seq_logp(logits, targets, mask, average):
    lp = (torch.log_softmax(logits.float(), -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1) * mask).sum(-1)
    return lp / mask.sum(-1).clamp(min=1) if average else lp

def compute_loss(model, reference_model, batch, beta, loss_type, average_logps):
    input_ids_w = batch["input_ids_w"].to(model.device)
    attention_mask_w = batch["attention_mask_w"].to(model.device)
    is_response_token_w = batch["is_response_token_w"].to(model.device)

    input_ids_l = batch["input_ids_l"].to(model.device)
    attention_mask_l = batch["attention_mask_l"].to(model.device)
    is_response_token_l = batch["is_response_token_l"].to(model.device)

    logits_w = model(input_ids=input_ids_w, attention_mask=attention_mask_w).logits
    logits_w = logits_w[:, :-1]
    targets_w = input_ids_w[:, 1:]
    mask_w =  is_response_token_w[:, 1:] * attention_mask_w[:, 1:]

    logits_l = model(input_ids=input_ids_l, attention_mask=attention_mask_l).logits
    logits_l = logits_l[:, :-1]
    targets_l = input_ids_l[:, 1:]
    mask_l = is_response_token_l[:, 1:] * attention_mask_l[:, 1:]

    pi_w = seq_logp(logits_w, targets_w, mask_w, average_logps)
    pi_l = seq_logp(logits_l, targets_l, mask_l, average_logps)

    with torch.no_grad():
        ref_logits_w = reference_model(input_ids=input_ids_w, attention_mask=attention_mask_w).logits[:, :-1]
        ref_logits_l = reference_model(input_ids=input_ids_l, attention_mask=attention_mask_l).logits[:, :-1]
        ref_w = seq_logp(ref_logits_w, targets_w, mask_w, average_logps)
        ref_l = seq_logp(ref_logits_l, targets_l, mask_l, average_logps)

    h = (pi_w - ref_w) - (pi_l - ref_l)
    if loss_type == 'ipo':
        loss = ((h - 1 / (2 * beta)) ** 2).mean()
    else:
        loss = -F.logsigmoid(beta * h).mean()
    return loss, h.detach()

@torch.no_grad()
def evaluate(model, reference_model, dataloader, beta, loss_type, average_logps, max_batches=None):
    was_training = model.training
    model.eval()
    total_loss, total_acc, total_margin, n = 0.0, 0.0, 0.0, 0
    for i, batch in enumerate(tqdm.tqdm(dataloader, desc="eval")):
        if max_batches is not None and i >= max_batches:
            break
        loss, h = compute_loss(model, reference_model, batch, beta, loss_type, average_logps)
        batch_sz = h.shape[0]
        total_loss += loss.item() * batch_sz
        total_acc += (h > 0).float().sum().item()
        total_margin += h.sum().item()
        n += batch_sz
    if was_training:
        model.train()
    return {"eval/loss": total_loss / n, "eval/pref_acc": total_acc / n, "eval/margin": total_margin / n}

def train(
    model, 
    tokenizer, 
    reference_model,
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
    beta=0.1,
    average_logps=False,
    loss_type='dpo',
    max_steps=-1,
    max_eval_batches=None,
):
    global_step = 0
    for epoch in range(num_epochs):
        if max_steps > 0 and global_step >= max_steps:
            break
        optimizer.zero_grad()
        accum_loss = 0.0
        for micro_step, batch in enumerate(tqdm.tqdm(train_dataloader, desc=f"epoch {epoch}")):
            loss, _ = compute_loss(model, reference_model, batch, beta, loss_type, average_logps)
            (loss / gradient_accumulation_steps).backward()
            accum_loss += loss.item() / gradient_accumulation_steps
            
            if (micro_step + 1) % gradient_accumulation_steps == 0:
                if gradient_clipping is not None and gradient_clipping > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                else:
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

                if max_steps > 0 and global_step >= max_steps:
                    break

    metrics = evaluate(model, reference_model, test_dataloader, beta, loss_type, average_logps,
                       max_batches=max_eval_batches)
    wandb.log(metrics, step=global_step)
    print(f"Final eval/loss={metrics['eval/loss']:.4f}")

    if save_model:
        save_checkpoint(model=model, tokenizer=tokenizer, optimizer=optimizer, scheduler=scheduler, output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--dataset_name', type=str, default='asingh15/countdown_tasks_3to4-dpo')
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
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--average_logps', type=int, default=0)
    parser.add_argument('--loss_type', type=str, default='dpo')
    parser.add_argument('--max_steps', type=int, default=-1, help='stop after this many optimizer steps')
    parser.add_argument('--max_eval_batches', type=int, default=None, help='cap on test batches for the final eval')
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer, reference_model = get_model(args.model_name, args.device, use_gradient_checkpointing=args.gradient_checkpointing)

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
        reference_model,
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
        args.beta,
        args.average_logps,
        args.loss_type,
        args.max_steps,
        args.max_eval_batches,
    )

if __name__ == "__main__":
    main()
