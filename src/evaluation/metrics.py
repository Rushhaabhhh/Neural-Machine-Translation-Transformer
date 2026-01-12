import math
from collections import Counter
import numpy as np


def get_ngrams(tokens, n):
    """Get n-grams from a list of tokens"""
    ngrams = []
    for i in range(len(tokens) - n + 1):
        ngrams.append(tuple(tokens[i:i+n]))
    return ngrams


def calculate_bleu(reference, hypothesis, max_n=4, weights=None):
    """
    Calculate BLEU score for a single reference-hypothesis pair
    
    Args:
        reference: List of reference tokens
        hypothesis: List of hypothesis tokens
        max_n: Maximum n-gram order
        weights: Weights for each n-gram order (default: uniform)
    
    Returns:
        BLEU score
    """
    if weights is None:
        weights = [1.0/max_n] * max_n
    
    # Calculate brevity penalty
    ref_len = len(reference)
    hyp_len = len(hypothesis)
    
    if hyp_len == 0:
        return 0.0
    
    if hyp_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / hyp_len)
    
    # Calculate precision for each n-gram
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(get_ngrams(reference, n))
        hyp_ngrams = Counter(get_ngrams(hypothesis, n))
        
        # Count matches
        matches = 0
        total = 0
        for ngram, count in hyp_ngrams.items():
            matches += min(count, ref_ngrams.get(ngram, 0))
            total += count
        
        if total == 0:
            precision = 0.0
        else:
            precision = matches / total
        
        precisions.append(precision)
    
    # Calculate geometric mean
    if min(precisions) > 0:
        log_precisions = [weights[i] * math.log(precisions[i]) for i in range(max_n)]
        geo_mean = math.exp(sum(log_precisions))
    else:
        geo_mean = 0.0
    
    bleu = bp * geo_mean
    
    return bleu


def calculate_corpus_bleu(references, hypotheses, max_n=4):
    """
    Calculate corpus-level BLEU score
    
    Args:
        references: List of reference token lists
        hypotheses: List of hypothesis token lists
        max_n: Maximum n-gram order
    
    Returns:
        Corpus BLEU score
    """
    assert len(references) == len(hypotheses), "Must have same number of references and hypotheses"
    
    # Aggregate counts across corpus
    total_matches = [0] * max_n
    total_possible = [0] * max_n
    total_ref_len = 0
    total_hyp_len = 0
    
    for reference, hypothesis in zip(references, hypotheses):
        ref_len = len(reference)
        hyp_len = len(hypothesis)
        
        total_ref_len += ref_len
        total_hyp_len += hyp_len
        
        for n in range(1, max_n + 1):
            ref_ngrams = Counter(get_ngrams(reference, n))
            hyp_ngrams = Counter(get_ngrams(hypothesis, n))
            
            matches = 0
            possible = 0
            for ngram, count in hyp_ngrams.items():
                matches += min(count, ref_ngrams.get(ngram, 0))
                possible += count
            
            total_matches[n-1] += matches
            total_possible[n-1] += possible
    
    # Calculate brevity penalty
    if total_hyp_len > total_ref_len:
        bp = 1.0
    elif total_hyp_len == 0:
        return 0.0
    else:
        bp = math.exp(1 - total_ref_len / total_hyp_len)
    
    # Calculate precisions
    precisions = []
    for n in range(max_n):
        if total_possible[n] == 0:
            precision = 0.0
        else:
            precision = total_matches[n] / total_possible[n]
        precisions.append(precision)
    
    # Calculate geometric mean
    weights = [1.0/max_n] * max_n
    if min(precisions) > 0:
        log_precisions = [weights[i] * math.log(precisions[i]) for i in range(max_n)]
        geo_mean = math.exp(sum(log_precisions))
    else:
        geo_mean = 0.0
    
    bleu = bp * geo_mean
    
    return bleu


def evaluate_model(model, test_loader, src_tokenizer, tgt_tokenizer, device, max_samples=None):
    """
    Evaluate model on test set and calculate BLEU score
    
    Args:
        model: Trained model
        test_loader: Test data loader
        src_tokenizer: Source tokenizer
        tgt_tokenizer: Target tokenizer
        device: Device
        max_samples: Maximum number of samples to evaluate (None for all)
    
    Returns:
        Dictionary with evaluation metrics
    """
    from inference.translate import translate
    
    model.eval()
    
    references = []
    hypotheses_greedy = []
    hypotheses_beam = []
    
    num_samples = 0
    for batch in test_loader:
        src = batch['src']
        tgt = batch['tgt']
        
        for i in range(src.size(0)):
            if max_samples is not None and num_samples >= max_samples:
                break
            
            # Get source sentence
            src_indices = src[i].tolist()
            src_sentence = src_tokenizer.decode(src_indices, skip_special_tokens=True)
            
            # Get reference
            tgt_indices = tgt[i].tolist()
            ref_tokens = [idx for idx in tgt_indices if idx not in [
                tgt_tokenizer.PAD_IDX, tgt_tokenizer.SOS_IDX, tgt_tokenizer.EOS_IDX
            ]]
            references.append(ref_tokens)
            
            # Greedy decode
            translation_greedy = translate(
                model, src_sentence, src_tokenizer, tgt_tokenizer,
                device, method='greedy'
            )
            hyp_indices_greedy = tgt_tokenizer.encode(translation_greedy, add_special_tokens=False)
            hypotheses_greedy.append(hyp_indices_greedy)
            
            # Beam search decode
            translation_beam = translate(
                model, src_sentence, src_tokenizer, tgt_tokenizer,
                device, method='beam', beam_width=5
            )
            hyp_indices_beam = tgt_tokenizer.encode(translation_beam, add_special_tokens=False)
            hypotheses_beam.append(hyp_indices_beam)
            
            num_samples += 1
        
        if max_samples is not None and num_samples >= max_samples:
            break
    
    # Calculate BLEU scores
    bleu_greedy = calculate_corpus_bleu(references, hypotheses_greedy)
    bleu_beam = calculate_corpus_bleu(references, hypotheses_beam)
    
    results = {
        'num_samples': num_samples,
        'bleu_greedy': bleu_greedy * 100,  # Convert to percentage
        'bleu_beam': bleu_beam * 100,
        'references': references[:10],  # Store first 10 for inspection
        'hypotheses_greedy': hypotheses_greedy[:10],
        'hypotheses_beam': hypotheses_beam[:10],
    }
    
    return results


def print_evaluation_results(results):
    """Print evaluation results in a nice format"""
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"Number of samples: {results['num_samples']}")
    print(f"BLEU Score (Greedy):      {results['bleu_greedy']:.2f}")
    print(f"BLEU Score (Beam Search): {results['bleu_beam']:.2f}")
    print("="*50 + "\n")


def calculate_perplexity(loss):
    """Calculate perplexity from loss"""
    return math.exp(loss)


def calculate_accuracy(logits, targets, pad_idx):
    """
    Calculate token-level accuracy
    
    Args:
        logits: (batch, seq_len, vocab_size)
        targets: (batch, seq_len)
        pad_idx: Padding index to ignore
    
    Returns:
        Accuracy
    """
    predictions = logits.argmax(dim=-1)
    mask = (targets != pad_idx)
    correct = (predictions == targets) & mask
    accuracy = correct.sum().float() / mask.sum().float()
    return accuracy.item()


class TranslationMetrics:
    """Class to track translation metrics"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_loss = 0
        self.total_tokens = 0
        self.bleu_scores = []
    
    def update_loss(self, loss, num_tokens):
        self.total_loss += loss * num_tokens
        self.total_tokens += num_tokens
    
    def update_bleu(self, bleu_score):
        self.bleu_scores.append(bleu_score)
    
    def get_average_loss(self):
        if self.total_tokens == 0:
            return 0
        return self.total_loss / self.total_tokens
    
    def get_perplexity(self):
        return math.exp(self.get_average_loss())
    
    def get_average_bleu(self):
        if len(self.bleu_scores) == 0:
            return 0
        return np.mean(self.bleu_scores)
    
    def summary(self):
        return {
            'loss': self.get_average_loss(),
            'perplexity': self.get_perplexity(),
            'bleu': self.get_average_bleu()
        }