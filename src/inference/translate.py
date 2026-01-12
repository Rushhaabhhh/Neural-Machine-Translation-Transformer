import torch
import torch.nn.functional as F
from queue import PriorityQueue
import operator


def greedy_decode(model, src, src_mask, max_len, start_token, end_token, device):
    """
    Simple greedy decoding - select token with highest probability at each step
    
    Args:
        model: Transformer model
        src: Source sequence (1, src_seq_len)
        src_mask: Source mask
        max_len: Maximum generation length
        start_token: Start token index
        end_token: End token index
        device: Device
    
    Returns:
        Generated sequence
    """
    model.eval()
    
    with torch.no_grad():
        # Encode source
        encoder_output = model.encode(src, src_mask)
        
        # Start with SOS token
        tgt = torch.ones(1, 1).fill_(start_token).type_as(src).long()
        
        for i in range(max_len - 1):
            # Create target mask (causal mask)
            tgt_mask = torch.triu(
                torch.ones(tgt.size(1), tgt.size(1)), diagonal=1
            ).bool()
            tgt_mask = ~tgt_mask.unsqueeze(0).unsqueeze(0).to(device)
            
            # Decode
            decoder_output = model.decode(tgt, encoder_output, src_mask, tgt_mask)
            logits = model.output_projection(decoder_output)
            
            # Get next token (greedy)
            next_token = logits[:, -1, :].argmax(dim=-1)
            
            # Append to sequence
            tgt = torch.cat([tgt, next_token.unsqueeze(0)], dim=1)
            
            # Stop if EOS token generated
            if next_token.item() == end_token:
                break
    
    return tgt


class BeamSearchNode:
    """Node for beam search"""
    def __init__(self, decoder_hidden, previous_node, token_id, log_prob, length):
        self.decoder_hidden = decoder_hidden
        self.previous_node = previous_node
        self.token_id = token_id
        self.log_prob = log_prob
        self.length = length
    
    def eval(self, alpha=0.7):
        """Calculate score with length penalty"""
        return self.log_prob / float(self.length - 1 + 1e-6) ** alpha
    
    def __lt__(self, other):
        return self.eval() < other.eval()
    
    def __gt__(self, other):
        return self.eval() > other.eval()


def beam_search_decode(model, src, src_mask, beam_width, max_len, 
                       start_token, end_token, device, alpha=0.7):
    """
    Beam search decoding for better translation quality
    
    Args:
        model: Transformer model
        src: Source sequence (1, src_seq_len)
        src_mask: Source mask
        beam_width: Beam width (number of hypotheses to maintain)
        max_len: Maximum generation length
        start_token: Start token index
        end_token: End token index
        device: Device
        alpha: Length penalty coefficient
    
    Returns:
        Best generated sequence
    """
    model.eval()
    
    with torch.no_grad():
        # Encode source
        encoder_output = model.encode(src, src_mask)
        
        # Initialize beam
        start_node = BeamSearchNode(
            decoder_hidden=None,
            previous_node=None,
            token_id=start_token,
            log_prob=0.0,
            length=1
        )
        
        nodes = PriorityQueue()
        nodes.put((-start_node.eval(), start_node))
        
        end_nodes = []
        
        for _ in range(max_len):
            # Get current best nodes
            if nodes.qsize() == 0:
                break
            
            current_beam = []
            for _ in range(min(beam_width, nodes.qsize())):
                score, node = nodes.get()
                current_beam.append((score, node))
            
            # Check if any nodes have reached end
            for score, node in current_beam:
                if node.token_id == end_token:
                    end_nodes.append((score, node))
                    continue
                
                # Generate next tokens for this node
                # Reconstruct sequence up to this point
                tokens = []
                current = node
                while current is not None:
                    tokens.append(current.token_id)
                    current = current.previous_node
                tokens = tokens[::-1]
                
                # Create target tensor
                tgt = torch.LongTensor([tokens]).to(device)
                
                # Create target mask
                tgt_mask = torch.triu(
                    torch.ones(tgt.size(1), tgt.size(1)), diagonal=1
                ).bool()
                tgt_mask = ~tgt_mask.unsqueeze(0).unsqueeze(0).to(device)
                
                # Decode
                decoder_output = model.decode(tgt, encoder_output, src_mask, tgt_mask)
                logits = model.output_projection(decoder_output)
                
                # Get log probabilities
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                
                # Get top-k tokens
                top_log_probs, top_indices = torch.topk(log_probs, beam_width)
                
                # Create new nodes
                for k in range(beam_width):
                    token_id = top_indices[0, k].item()
                    log_prob = top_log_probs[0, k].item()
                    
                    new_node = BeamSearchNode(
                        decoder_hidden=None,
                        previous_node=node,
                        token_id=token_id,
                        log_prob=node.log_prob + log_prob,
                        length=node.length + 1
                    )
                    
                    nodes.put((-new_node.eval(alpha), new_node))
            
            # Keep only top beam_width nodes
            temp_nodes = PriorityQueue()
            for _ in range(min(beam_width, nodes.qsize())):
                temp_nodes.put(nodes.get())
            nodes = temp_nodes
            
            # Early stopping if we have enough end nodes
            if len(end_nodes) >= beam_width:
                break
        
        # If no end nodes, get best from queue
        if len(end_nodes) == 0:
            for _ in range(nodes.qsize()):
                score, node = nodes.get()
                end_nodes.append((score, node))
        
        # Get best node
        end_nodes = sorted(end_nodes, key=operator.itemgetter(0))
        best_node = end_nodes[0][1]
        
        # Reconstruct sequence
        tokens = []
        current = best_node
        while current is not None:
            tokens.append(current.token_id)
            current = current.previous_node
        
        tokens = tokens[::-1]
        
        return torch.LongTensor([tokens])


def translate(model, src_sentence, src_tokenizer, tgt_tokenizer, device,
              max_len=100, method='greedy', beam_width=5):
    """
    Translate a source sentence to target language
    
    Args:
        model: Trained Transformer model
        src_sentence: Source sentence (string)
        src_tokenizer: Source tokenizer
        tgt_tokenizer: Target tokenizer
        device: Device
        max_len: Maximum generation length
        method: 'greedy' or 'beam'
        beam_width: Beam width for beam search
    
    Returns:
        Translated sentence (string)
    """
    model.eval()
    
    # Encode source sentence
    src_indices = src_tokenizer.encode(src_sentence, add_special_tokens=True)
    src = torch.LongTensor([src_indices]).to(device)
    
    # Create source mask
    src_mask = torch.ones(1, 1, 1, src.size(1)).to(device)
    
    # Decode
    if method == 'greedy':
        output = greedy_decode(
            model, src, src_mask, max_len,
            tgt_tokenizer.SOS_IDX, tgt_tokenizer.EOS_IDX, device
        )
    elif method == 'beam':
        output = beam_search_decode(
            model, src, src_mask, beam_width, max_len,
            tgt_tokenizer.SOS_IDX, tgt_tokenizer.EOS_IDX, device
        )
    else:
        raise ValueError(f"Unknown decoding method: {method}")
    
    # Decode output
    output_indices = output[0].cpu().tolist()
    translated = tgt_tokenizer.decode(output_indices, skip_special_tokens=True)
    
    return translated


def batch_translate(model, src_sentences, src_tokenizer, tgt_tokenizer, device,
                    max_len=100, method='greedy', beam_width=5):
    """
    Translate multiple sentences
    
    Args:
        model: Trained Transformer model
        src_sentences: List of source sentences
        src_tokenizer: Source tokenizer
        tgt_tokenizer: Target tokenizer
        device: Device
        max_len: Maximum generation length
        method: 'greedy' or 'beam'
        beam_width: Beam width for beam search
    
    Returns:
        List of translated sentences
    """
    translations = []
    
    for src_sentence in src_sentences:
        translation = translate(
            model, src_sentence, src_tokenizer, tgt_tokenizer,
            device, max_len, method, beam_width
        )
        translations.append(translation)
    
    return translations


def interactive_translate(model, src_tokenizer, tgt_tokenizer, device, 
                         method='beam', beam_width=5):
    """
    Interactive translation loop
    
    Args:
        model: Trained model
        src_tokenizer: Source tokenizer
        tgt_tokenizer: Target tokenizer
        device: Device
        method: Decoding method
        beam_width: Beam width
    """
    print("\n" + "="*50)
    print("Interactive Translation")
    print("="*50)
    print(f"Decoding method: {method}")
    if method == 'beam':
        print(f"Beam width: {beam_width}")
    print("Type 'quit' to exit")
    print("="*50 + "\n")
    
    while True:
        src_sentence = input("Enter source sentence: ").strip()
        
        if src_sentence.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not src_sentence:
            continue
        
        try:
            translation = translate(
                model, src_sentence, src_tokenizer, tgt_tokenizer,
                device, method=method, beam_width=beam_width
            )
            print(f"Translation: {translation}\n")
        except Exception as e:
            print(f"Error: {e}\n")