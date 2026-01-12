"""
Standalone training script for Transformer NMT
This file contains everything needed to train the model in one place
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
from tqdm import tqdm
import time

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================================
# PART 1: MODEL ARCHITECTURE
# ============================================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, V)
        return output, attention_weights
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(output)
        
        return output, attention_weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model=512, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class FeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        attn_output, _ = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        cross_attn_output, _ = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, 
                 num_heads=8, num_layers=6, d_ff=2048, dropout=0.1, max_len=5000):
        super().__init__()
        self.d_model = d_model
        
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)
        self._init_parameters()
    
    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def encode(self, src, src_mask):
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x
    
    def decode(self, tgt, encoder_output, src_mask, tgt_mask):
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return x
    
    def forward(self, src, tgt, src_mask, tgt_mask):
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        logits = self.output_projection(decoder_output)
        return logits


def create_masks(src, tgt, pad_idx):
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
    tgt_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(3)
    tgt_len = tgt.size(1)
    nopeak_mask = torch.triu(torch.ones(tgt_len, tgt_len), diagonal=1).bool().to(tgt.device)
    tgt_mask = tgt_mask & ~nopeak_mask.unsqueeze(0).unsqueeze(0)
    return src_mask, tgt_mask


# ============================================================================
# PART 2: DATA PREPARATION
# ============================================================================

def generate_sample_data(num_samples=5000):
    templates = [
        ("The cat is sleeping.", "Die Katze schläft."),
        ("I love pizza.", "Ich liebe Pizza."),
        ("Good morning!", "Guten Morgen!"),
        ("How are you?", "Wie geht es dir?"),
        ("The weather is nice.", "Das Wetter ist schön."),
    ]
    src, tgt = [], []
    for _ in range(num_samples):
        en, de = random.choice(templates)
        src.append(en)
        tgt.append(de)
    return src, tgt


class SimpleTokenizer:
    def __init__(self):
        self.word2idx = {'<pad>': 0, '<unk>': 1, '<sos>': 2, '<eos>': 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.PAD_IDX, self.UNK_IDX, self.SOS_IDX, self.EOS_IDX = 0, 1, 2, 3
    
    def build_vocab(self, sentences):
        for sentence in sentences:
            for word in sentence.lower().split():
                if word not in self.word2idx:
                    idx = len(self.word2idx)
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word
    
    def encode(self, text):
        indices = [self.SOS_IDX]
        for word in text.lower().split():
            indices.append(self.word2idx.get(word, self.UNK_IDX))
        indices.append(self.EOS_IDX)
        return indices
    
    def decode(self, indices):
        return ' '.join([self.idx2word.get(idx, '<unk>') 
                        for idx in indices if idx not in [0, 2, 3]])
    
    def __len__(self):
        return len(self.word2idx)


# ============================================================================
# PART 3: TRAINING
# ============================================================================

def train_epoch(model, data, optimizer, criterion, device, pad_idx):
    model.train()
    total_loss = 0
    
    for src_batch, tgt_batch in tqdm(data, desc="Training"):
        src = torch.LongTensor(src_batch).to(device)
        tgt = torch.LongTensor(tgt_batch).to(device)
        
        src_mask, tgt_mask = create_masks(src, tgt[:, :-1], pad_idx)
        logits = model(src, tgt[:, :-1], src_mask, tgt_mask)
        
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(data)


# ============================================================================
# PART 4: MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("Neural Machine Translation with Transformer from Scratch")
    print("="*70)
    
    # Generate data
    print("\n1. Generating data...")
    src_sentences, tgt_sentences = generate_sample_data(5000)
    print(f"   Generated {len(src_sentences)} sentence pairs")
    
    # Build tokenizers
    print("\n2. Building tokenizers...")
    src_tokenizer = SimpleTokenizer()
    src_tokenizer.build_vocab(src_sentences)
    tgt_tokenizer = SimpleTokenizer()
    tgt_tokenizer.build_vocab(tgt_sentences)
    print(f"   Source vocab: {len(src_tokenizer)}")
    print(f"   Target vocab: {len(tgt_tokenizer)}")
    
    # Prepare data
    print("\n3. Preparing datasets...")
    data = []
    for src, tgt in zip(src_sentences[:100], tgt_sentences[:100]):  # Small subset for quick demo
        src_enc = src_tokenizer.encode(src)
        tgt_enc = tgt_tokenizer.encode(tgt)
        if len(src_enc) < 15 and len(tgt_enc) < 15:
            data.append((src_enc, tgt_enc))
    
    # Create batches
    batch_size = 8
    batches = []
    for i in range(0, len(data), batch_size):
        batch = data[i:i+batch_size]
        max_src = max(len(x[0]) for x in batch)
        max_tgt = max(len(x[1]) for x in batch)
        src_batch = [x[0] + [0]*(max_src-len(x[0])) for x in batch]
        tgt_batch = [x[1] + [0]*(max_tgt-len(x[1])) for x in batch]
        batches.append((src_batch, tgt_batch))
    
    print(f"   Created {len(batches)} batches")
    
    # Initialize model
    print("\n4. Initializing model...")
    model = Transformer(
        src_vocab_size=len(src_tokenizer),
        tgt_vocab_size=len(tgt_tokenizer),
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512,
        dropout=0.1
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {num_params:,}")
    
    # Setup training
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    # Train
    print("\n5. Training...")
    NUM_EPOCHS = 5
    for epoch in range(1, NUM_EPOCHS + 1):
        loss = train_epoch(model, batches, optimizer, criterion, device, 0)
        print(f"   Epoch {epoch}/{NUM_EPOCHS} - Loss: {loss:.4f}")
    
    # Test translation
    print("\n6. Testing translation...")
    model.eval()
    test_sentence = "I love pizza."
    print(f"   Source: {test_sentence}")
    
    src = torch.LongTensor([src_tokenizer.encode(test_sentence)]).to(device)
    src_mask = torch.ones(1, 1, 1, src.size(1)).to(device)
    
    encoder_output = model.encode(src, src_mask)
    tgt = torch.ones(1, 1).fill_(tgt_tokenizer.SOS_IDX).type_as(src).long()
    
    for i in range(20):
        tgt_mask = torch.triu(torch.ones(tgt.size(1), tgt.size(1)), diagonal=1).bool()
        tgt_mask = ~tgt_mask.unsqueeze(0).unsqueeze(0).to(device)
        decoder_output = model.decode(tgt, encoder_output, src_mask, tgt_mask)
        logits = model.output_projection(decoder_output)
        next_token = logits[:, -1, :].argmax(dim=-1)
        tgt = torch.cat([tgt, next_token.unsqueeze(0)], dim=1)
        if next_token.item() == tgt_tokenizer.EOS_IDX:
            break
    
    translation = tgt_tokenizer.decode(tgt[0].cpu().tolist())
    print(f"   Translation: {translation}")
    
    print("\n" + "="*70)
    print("Training complete!")
    print("="*70)