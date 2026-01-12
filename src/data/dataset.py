import torch
from torch.utils.data import Dataset, DataLoader
import random


class TranslationDataset(Dataset):
    """Dataset for machine translation"""
    def __init__(self, src_sentences, tgt_sentences, src_tokenizer, tgt_tokenizer, max_len=100):
        """
        Args:
            src_sentences: List of source language sentences
            tgt_sentences: List of target language sentences
            src_tokenizer: Tokenizer for source language
            tgt_tokenizer: Tokenizer for target language
            max_len: Maximum sequence length
        """
        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len = max_len
        
        # Filter out sentences that are too long
        valid_pairs = []
        for src, tgt in zip(src_sentences, tgt_sentences):
            src_tokens = src_tokenizer.tokenize(src)
            tgt_tokens = tgt_tokenizer.tokenize(tgt)
            if len(src_tokens) < max_len and len(tgt_tokens) < max_len:
                valid_pairs.append((src, tgt))
        
        self.src_sentences, self.tgt_sentences = zip(*valid_pairs)
        print(f"Dataset created with {len(self.src_sentences)} sentence pairs")
    
    def __len__(self):
        return len(self.src_sentences)
    
    def __getitem__(self, idx):
        src_text = self.src_sentences[idx]
        tgt_text = self.tgt_sentences[idx]
        
        # Encode sentences
        src_indices = self.src_tokenizer.encode(src_text, add_special_tokens=True)
        tgt_indices = self.tgt_tokenizer.encode(tgt_text, add_special_tokens=True)
        
        return {
            'src': src_indices,
            'tgt': tgt_indices,
            'src_text': src_text,
            'tgt_text': tgt_text
        }


def collate_fn(batch, pad_idx=0):
    """
    Custom collate function to pad sequences to the same length in a batch
    """
    # Get max lengths in batch
    src_max_len = max([len(item['src']) for item in batch])
    tgt_max_len = max([len(item['tgt']) for item in batch])
    
    src_batch = []
    tgt_batch = []
    
    for item in batch:
        src = item['src']
        tgt = item['tgt']
        
        # Pad sequences
        src_padded = src + [pad_idx] * (src_max_len - len(src))
        tgt_padded = tgt + [pad_idx] * (tgt_max_len - len(tgt))
        
        src_batch.append(src_padded)
        tgt_batch.append(tgt_padded)
    
    return {
        'src': torch.LongTensor(src_batch),
        'tgt': torch.LongTensor(tgt_batch)
    }


def load_data(src_file, tgt_file, max_lines=None):
    """
    Load parallel data from files
    
    Args:
        src_file: Path to source language file
        tgt_file: Path to target language file
        max_lines: Maximum number of lines to load (None for all)
    
    Returns:
        src_sentences, tgt_sentences: Lists of sentences
    """
    print(f"Loading data from {src_file} and {tgt_file}...")
    
    with open(src_file, 'r', encoding='utf-8') as f:
        src_sentences = [line.strip() for line in f.readlines()]
    
    with open(tgt_file, 'r', encoding='utf-8') as f:
        tgt_sentences = [line.strip() for line in f.readlines()]
    
    assert len(src_sentences) == len(tgt_sentences), "Source and target files must have same number of lines"
    
    if max_lines is not None:
        src_sentences = src_sentences[:max_lines]
        tgt_sentences = tgt_sentences[:max_lines]
    
    print(f"Loaded {len(src_sentences)} sentence pairs")
    
    return src_sentences, tgt_sentences


def create_dataloaders(src_sentences, tgt_sentences, src_tokenizer, tgt_tokenizer,
                       batch_size=32, max_len=100, train_split=0.9):
    """
    Create train and validation dataloaders
    
    Args:
        src_sentences: List of source sentences
        tgt_sentences: List of target sentences
        src_tokenizer: Source tokenizer
        tgt_tokenizer: Target tokenizer
        batch_size: Batch size
        max_len: Maximum sequence length
        train_split: Fraction of data to use for training
    
    Returns:
        train_loader, val_loader
    """
    # Shuffle and split data
    pairs = list(zip(src_sentences, tgt_sentences))
    random.shuffle(pairs)
    
    split_idx = int(len(pairs) * train_split)
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]
    
    train_src, train_tgt = zip(*train_pairs)
    val_src, val_tgt = zip(*val_pairs)
    
    print(f"Train set: {len(train_src)} pairs")
    print(f"Validation set: {len(val_src)} pairs")
    
    # Create datasets
    train_dataset = TranslationDataset(train_src, train_tgt, src_tokenizer, tgt_tokenizer, max_len)
    val_dataset = TranslationDataset(val_src, val_tgt, src_tokenizer, tgt_tokenizer, max_len)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda x: collate_fn(x, pad_idx=src_tokenizer.PAD_IDX)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda x: collate_fn(x, pad_idx=src_tokenizer.PAD_IDX)
    )
    
    return train_loader, val_loader


# Sample data generator for testing
def generate_sample_data(num_samples=1000):
    """
    Generate sample English-German translation pairs for testing
    """
    templates_en_de = [
        ("The cat is sleeping.", "Die Katze schläft."),
        ("I love pizza.", "Ich liebe Pizza."),
        ("The weather is nice today.", "Das Wetter ist heute schön."),
        ("How are you?", "Wie geht es dir?"),
        ("Good morning!", "Guten Morgen!"),
        ("Thank you very much.", "Vielen Dank."),
        ("Where is the train station?", "Wo ist der Bahnhof?"),
        ("I am learning German.", "Ich lerne Deutsch."),
        ("The book is on the table.", "Das Buch ist auf dem Tisch."),
        ("She is my friend.", "Sie ist meine Freundin."),
        ("We are going to the park.", "Wir gehen in den Park."),
        ("The dog is running fast.", "Der Hund rennt schnell."),
        ("I need some water.", "Ich brauche etwas Wasser."),
        ("What time is it?", "Wie spät ist es?"),
        ("Have a nice day!", "Einen schönen Tag!"),
        ("The sun is shining.", "Die Sonne scheint."),
        ("I can speak English.", "Ich kann Englisch sprechen."),
        ("This is delicious.", "Das ist lecker."),
        ("Where do you live?", "Wo wohnst du?"),
        ("I am hungry.", "Ich habe Hunger."),
    ]
    
    src_sentences = []
    tgt_sentences = []
    
    # Generate samples by repeating and slightly modifying templates
    for _ in range(num_samples):
        en, de = random.choice(templates_en_de)
        src_sentences.append(en)
        tgt_sentences.append(de)
    
    return src_sentences, tgt_sentences


def download_multi30k_dataset():
    """
    Download Multi30k dataset (English-German)
    This is a small dataset good for quick experiments
    """
    try:
        from torchtext.datasets import Multi30k
        from torchtext.data.utils import get_tokenizer
        
        # Download data
        train_iter, val_iter, test_iter = Multi30k(language_pair=('en', 'de'))
        
        # Extract sentences
        train_src, train_tgt = [], []
        for src, tgt in train_iter:
            train_src.append(src)
            train_tgt.append(tgt)
        
        val_src, val_tgt = [], []
        for src, tgt in val_iter:
            val_src.append(src)
            val_tgt.append(tgt)
        
        print(f"Downloaded Multi30k dataset:")
        print(f"  Train: {len(train_src)} pairs")
        print(f"  Val: {len(val_src)} pairs")
        
        return (train_src, train_tgt), (val_src, val_tgt)
    
    except Exception as e:
        print(f"Error downloading Multi30k: {e}")
        print("Using generated sample data instead...")
        src, tgt = generate_sample_data(1000)
        split_idx = int(len(src) * 0.9)
        return (src[:split_idx], tgt[:split_idx]), (src[split_idx:], tgt[split_idx:])