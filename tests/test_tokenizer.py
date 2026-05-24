from data.tokenizer import BPETokenizer, CharTokenizer

# Test cases for CharTokenizer
# 1. test_char_tokenizer_round_trip_identity: Verify that encoding and then decoding returns the original text.
# 2. test_char_tokenizer_vocab_size_matches_unique_characters: Ensure that the vocabulary size matches the number of unique characters in the input text.

# Test cases for BPETokenizer
# 1. test_bpe_merge_count_matches_vocab_growth: Check that the number of merges corresponds to the increase in vocabulary size from the initial character set.
# 2. test_bpe_tokenizer_round_trip_identity: Verify that encoding and then decoding returns the original text for the BPE
# 3. test_bpe_compresses_repetitive_text_better_than_char_level: Ensure that the BPE tokenizer produces a shorter encoded sequence for repetitive text compared to the character-level tokenizer.

def test_char_tokenizer_round_trip_identity():
    text = "To be,\nor not to be?"
    tokenizer = CharTokenizer()
    tokenizer.build_vocab(text)

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_char_tokenizer_vocab_size_matches_unique_characters():
    text = "banana\nbread"
    tokenizer = CharTokenizer()
    tokenizer.build_vocab(text)

    assert tokenizer.vocab_size == len(set(text))


def test_bpe_merge_count_matches_vocab_growth():
    text = "banana bandana banana bandana"
    initial_chars = len(set(text))
    tokenizer = BPETokenizer(vocab_size=initial_chars + 6)
    tokenizer.train(text)

    assert len(tokenizer.merges) == tokenizer.vocab_size - initial_chars


def test_bpe_tokenizer_round_trip_identity():
    text = "winter is coming\nwinter is here"
    tokenizer = BPETokenizer(vocab_size=len(set(text)) + 12)
    tokenizer.train(text)

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_bpe_compresses_repetitive_text_better_than_char_level():
    text = "hello hello hello hello"
    char_tokenizer = CharTokenizer()
    char_tokenizer.build_vocab(text)

    bpe_tokenizer = BPETokenizer(vocab_size=len(set(text)) + 10)
    bpe_tokenizer.train(text)

    assert len(bpe_tokenizer.encode(text)) < len(char_tokenizer.encode(text))

