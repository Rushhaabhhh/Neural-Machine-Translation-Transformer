import torch
import torch.nn as nn
from tqdm import tqdm
import time
import sys
sys.path.append('..')

from models.transformer import Transformer, create_masks
from training.utils import (
    TransformerScheduler, LabelSmoothing, count_parameters,
    save_checkpoint, AverageMeter
)


def train_epoch(model, dataloader, optimizer, criterion, scheduler, device, pad_idx):
    """Train for one epoch"""
    model.train()
    losses = AverageMeter()
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        src = batch['src'].to(device)  # (batch, src_seq_len)
        tgt = batch['tgt'].to(device)  # (batch, tgt_seq_len)
        
        # Create masks
        src_mask, tgt_mask = create_masks(src, tgt[:, :-1], pad_idx)
        
        # Forward pass (predict next token, so tgt input is shifted by 1)
        logits = model(src, tgt[:, :-1], src_mask, tgt_mask)
        
        # Compute loss
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt[:, 1:].reshape(-1)
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
        
        # Update metrics
        losses.update(loss.item(), src.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
        })
    
    return losses.avg


def validate(model, dataloader, criterion, device, pad_idx):
    """Validate model"""
    model.eval()
    losses = AverageMeter()
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            
            # Create masks
            src_mask, tgt_mask = create_masks(src, tgt[:, :-1], pad_idx)
            
            # Forward pass
            logits = model(src, tgt[:, :-1], src_mask, tgt_mask)
            
            # Compute loss
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                tgt[:, 1:].reshape(-1)
            )
            
            losses.update(loss.item(), src.size(0))
    
    return losses.avg


def train_model(model, train_loader, val_loader, optimizer, criterion, scheduler,
                num_epochs, device, pad_idx, checkpoint_dir='./checkpoints',
                save_every=1):
    """
    Complete training loop
    
    Args:
        model: Transformer model
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        criterion: Loss criterion
        scheduler: Learning rate scheduler
        num_epochs: Number of epochs to train
        device: Device to train on
        pad_idx: Padding token index
        checkpoint_dir: Directory to save checkpoints
        save_every: Save checkpoint every N epochs
    """
    print("\n" + "="*50)
    print("Starting Training")
    print("="*50)
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Device: {device}")
    print(f"Number of epochs: {num_epochs}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print("="*50 + "\n")
    
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    for epoch in range(1, num_epochs + 1):
        start_time = time.time()
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, 
                                scheduler, device, pad_idx)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device, pad_idx)
        
        # Record losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        # Calculate time
        epoch_time = time.time() - start_time
        
        # Print epoch summary
        print(f"\nEpoch {epoch}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Time: {epoch_time:.2f}s")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss,
                          f'{checkpoint_dir}/best_model.pt')
            print(f"  ✓ New best model saved! (val_loss: {val_loss:.4f})")
        
        # Save periodic checkpoint
        if epoch % save_every == 0:
            save_checkpoint(model, optimizer, epoch, val_loss,
                          f'{checkpoint_dir}/checkpoint_epoch_{epoch}.pt')
        
        print("-" * 50)
    
    print("\n" + "="*50)
    print("Training Complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("="*50 + "\n")
    
    return train_losses, val_losses


def quick_train_test():
    """Quick test of training loop with dummy data"""
    print("Running quick training test...")
    
    # Parameters
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    d_model = 256
    num_heads = 4
    num_layers = 2
    batch_size = 16
    num_batches = 10
    pad_idx = 0
    
    # Create model
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers
    ).to(device)
    
    print(f"Model created with {count_parameters(model):,} parameters")
    
    # Create dummy data
    class DummyDataset:
        def __init__(self, num_batches, batch_size):
            self.num_batches = num_batches
            self.batch_size = batch_size
        
        def __len__(self):
            return self.num_batches
        
        def __iter__(self):
            for _ in range(self.num_batches):
                src = torch.randint(1, src_vocab_size, (self.batch_size, 20))
                tgt = torch.randint(1, tgt_vocab_size, (self.batch_size, 20))
                yield {'src': src, 'tgt': tgt}
    
    train_loader = DummyDataset(num_batches, batch_size)
    val_loader = DummyDataset(num_batches // 2, batch_size)
    
    # Create optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    
    # Train for 2 epochs
    print("Training for 2 epochs...")
    train_losses, val_losses = train_model(
        model, train_loader, val_loader, optimizer, criterion,
        scheduler=None, num_epochs=2, device=device, pad_idx=pad_idx,
        checkpoint_dir='/tmp', save_every=1
    )
    
    print("✓ Training test passed!")
    return model, train_losses, val_losses


if __name__ == '__main__':
    quick_train_test()