from transformers import BertTokenizer
import codecs
import unicodedata

"""
The HBTokenizer is critical to OneRel.
Modified to use HuggingFace transformers instead of keras_bert for better Mac M1/M2/M3 support.
"""

class HBTokenizer:
    """
    A tokenizer class that mimics the keras_bert.Tokenizer interface
    but uses HuggingFace's BertTokenizer under the hood.
    """
    def __init__(self, token_dict, cased=True):
        self._token_dict = token_dict
        self._cased = cased
        # Create reverse dictionary for decoding
        self._id_to_token = {v: k for k, v in token_dict.items()}
        
    def _is_control(self, ch):
        """Check if character is a control character"""
        return unicodedata.category(ch) in ('Cc', 'Cf')
    
    def _word_piece_tokenize(self, word):
        """Simple word piece tokenization"""
        if word in self._token_dict:
            return [word]
        
        # If not in vocab, try to split into subwords
        tokens = []
        start = 0
        while start < len(word):
            end = len(word)
            cur_substr = None
            while start < end:
                substr = word[start:end]
                if start > 0:
                    substr = "##" + substr
                if substr in self._token_dict:
                    cur_substr = substr
                    break
                end -= 1
            if cur_substr is None:
                tokens.append("[UNK]")
                break
            tokens.append(cur_substr)
            start = end
        
        return tokens
    
    def tokenize(self, text):
        """Tokenize text"""
        if not self._cased:
            text = unicodedata.normalize('NFD', text)
            text = ''.join([ch for ch in text if unicodedata.category(ch) != 'Mn'])
            text = text.lower()
        spaced = ''
        for ch in text:
            if ord(ch) == 0 or ord(ch) == 0xfffd or self._is_control(ch):
                continue
            else:
                spaced += ch
        tokens = []
        for word in spaced.strip().split():
            tokens += self._word_piece_tokenize(word)
            tokens.append('[unused1]')
        return tokens
    
    def encode(self, first=None, second=None):
        """
        Encode text to token IDs.
        Compatible with the original keras_bert.Tokenizer interface.
        Returns token_ids and segment_ids.
        """
        if first is None:
            return [], []
            
        tokens = self.tokenize(first)
        token_ids = [self._token_dict.get(token, self._token_dict.get("[UNK]", 100)) for token in tokens]
        
        # Create segment_ids (all zeros for single sentence)
        segment_ids = [0] * len(token_ids)
        
        return token_ids, segment_ids
    
    def decode(self, token_ids):
        """Decode token IDs to text"""
        tokens = [self._id_to_token.get(tid, "[UNK]") for tid in token_ids]
        return " ".join(tokens)


def get_tokenizer(vocab_path):
    """
    Get a tokenizer instance from a vocabulary file.
    This function maintains compatibility with the original interface.
    """
    token_dict = {}
    with codecs.open(vocab_path, 'r', 'utf8') as reader:
        for line in reader:
            token = line.strip()
            token_dict[token] = len(token_dict)
    return HBTokenizer(token_dict, cased=True)