import torch
from collections import Counter
import re
import pickle


class SimpleTokenizer:
    """Simple word-level tokenizer with special tokens"""
    def __init__(self, vocab_size=32000):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        self.word_freq = Counter()
        
        # Special tokens
        self.PAD_TOKEN = '<pad>'
        self.UNK_TOKEN = '<unk>'
        self.SOS_TOKEN = '<sos>'
        self.EOS_TOKEN = '<eos>'
        
        self.PAD_IDX = 0
        self.UNK_IDX = 1
        self.SOS_IDX = 2
        self.EOS_IDX = 3
        
        # Initialize special tokens
        self.word2idx = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.UNK_TOKEN: self.UNK_IDX,
            self.SOS_TOKEN: self.SOS_IDX,
            self.EOS_TOKEN: self.EOS_IDX
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}
    
    def tokenize(self, text):
        """Simple tokenization - split by whitespace and punctuation"""
        # Lowercase and add spaces around punctuation
        text = text.lower()
        text = re.sub(r"([.!?,;:'])", r" \1 ", text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip().split()
    
    def build_vocab(self, sentences, min_freq=2):
        """Build vocabulary from list of sentences"""
        print(f"Building vocabulary from {len(sentences)} sentences...")
        
        # Count word frequencies
        for sentence in sentences:
            tokens = self.tokenize(sentence)
            self.word_freq.update(tokens)
        
        print(f"Total unique words: {len(self.word_freq)}")
        
        # Get most common words
        most_common = self.word_freq.most_common(self.vocab_size - 4)  # Reserve space for special tokens
        
        # Add to vocabulary (start from index 4, after special tokens)
        for word, freq in most_common:
            if freq >= min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        
        print(f"Final vocabulary size: {len(self.word2idx)}")
    
    def encode(self, text, add_special_tokens=True):
        """Convert text to list of indices"""
        tokens = self.tokenize(text)
        indices = []
        
        if add_special_tokens:
            indices.append(self.SOS_IDX)
        
        for token in tokens:
            indices.append(self.word2idx.get(token, self.UNK_IDX))
        
        if add_special_tokens:
            indices.append(self.EOS_IDX)
        
        return indices
    
    def decode(self, indices, skip_special_tokens=True):
        """Convert list of indices to text"""
        tokens = []
        for idx in indices:
            if skip_special_tokens and idx in [self.PAD_IDX, self.SOS_IDX, self.EOS_IDX]:
                continue
            tokens.append(self.idx2word.get(idx, self.UNK_TOKEN))
        
        # Join tokens and clean up spaces around punctuation
        text = ' '.join(tokens)
        text = re.sub(r'\s+([.!?,;:])', r'\1', text)
        return text
    
    def save(self, path):
        """Save tokenizer to file"""
        data = {
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'word_freq': self.word_freq,
            'vocab_size': self.vocab_size
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Tokenizer saved to {path}")
    
    def load(self, path):
        """Load tokenizer from file"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.word2idx = data['word2idx']
        self.idx2word = data['idx2word']
        self.word_freq = data['word_freq']
        self.vocab_size = data['vocab_size']
        print(f"Tokenizer loaded from {path}")
    
    def __len__(self):
        return len(self.word2idx)


class BPETokenizer:
    """Byte Pair Encoding tokenizer (simplified version)"""
    def __init__(self, vocab_size=32000, num_merges=10000):
        self.vocab_size = vocab_size
        self.num_merges = num_merges
        self.merges = {}
        self.vocab = {}
        
        # Special tokens
        self.PAD_TOKEN = '<pad>'
        self.UNK_TOKEN = '<unk>'
        self.SOS_TOKEN = '<sos>'
        self.EOS_TOKEN = '<eos>'
        
        self.PAD_IDX = 0
        self.UNK_IDX = 1
        self.SOS_IDX = 2
        self.EOS_IDX = 3
        
        # Initialize with special tokens
        self.vocab = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.UNK_TOKEN: self.UNK_IDX,
            self.SOS_TOKEN: self.SOS_IDX,
            self.EOS_TOKEN: self.EOS_IDX
        }
    
    def get_stats(self, word_freq):
        """Get frequency of adjacent character pairs"""
        pairs = Counter()
        for word, freq in word_freq.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[symbols[i], symbols[i + 1]] += freq
        return pairs
    
    def merge_vocab(self, pair, word_freq):
        """Merge the most frequent pair in vocabulary"""
        new_word_freq = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word in word_freq:
            new_word = word.replace(bigram, replacement)
            new_word_freq[new_word] = word_freq[word]
        
        return new_word_freq
    
    def build_vocab(self, sentences):
        """Build BPE vocabulary"""
        print(f"Building BPE vocabulary from {len(sentences)} sentences...")
        
        # Initialize word frequency with character-level splitting
        word_freq = Counter()
        for sentence in sentences:
            words = sentence.lower().split()
            for word in words:
                # Add end-of-word marker and split into characters
                word_chars = ' '.join(list(word)) + ' </w>'
                word_freq[word_chars] += 1
        
        # Perform BPE merges
        for i in range(self.num_merges):
            pairs = self.get_stats(word_freq)
            if not pairs:
                break
            
            best_pair = max(pairs, key=pairs.get)
            word_freq = self.merge_vocab(best_pair, word_freq)
            self.merges[best_pair] = i
            
            if (i + 1) % 1000 == 0:
                print(f"Completed {i + 1} merges")
        
        # Build final vocabulary
        idx = 4  # Start after special tokens
        for word in word_freq:
            for token in word.split():
                if token not in self.vocab:
                    self.vocab[token] = idx
                    idx += 1
                    if idx >= self.vocab_size:
                        break
            if idx >= self.vocab_size:
                break
        
        print(f"Final vocabulary size: {len(self.vocab)}")
    
    def encode(self, text):
        """Encode text using BPE"""
        # Simplified encoding - in practice, you'd use the learned merges
        words = text.lower().split()
        indices = [self.SOS_IDX]
        
        for word in words:
            # Character-level fallback
            word_chars = ' '.join(list(word)) + ' </w>'
            for char in word_chars.split():
                indices.append(self.vocab.get(char, self.UNK_IDX))
        
        indices.append(self.EOS_IDX)
        return indices
    
    def decode(self, indices):
        """Decode BPE indices to text"""
        # Simplified decoding
        idx2word = {v: k for k, v in self.vocab.items()}
        tokens = []
        for idx in indices:
            if idx in [self.PAD_IDX, self.SOS_IDX, self.EOS_IDX]:
                continue
            tokens.append(idx2word.get(idx, self.UNK_TOKEN))
        
        text = ''.join(tokens).replace('</w>', ' ').strip()
        return text
    
    def save(self, path):
        """Save BPE tokenizer"""
        data = {
            'vocab': self.vocab,
            'merges': self.merges,
            'vocab_size': self.vocab_size,
            'num_merges': self.num_merges
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"BPE tokenizer saved to {path}")
    
    def load(self, path):
        """Load BPE tokenizer"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.vocab = data['vocab']
        self.merges = data['merges']
        self.vocab_size = data['vocab_size']
        self.num_merges = data['num_merges']
        print(f"BPE tokenizer loaded from {path}")
    
    def __len__(self):
        return len(self.vocab)