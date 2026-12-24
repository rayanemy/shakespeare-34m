import random
import string

from data.tokenizer import BPETokenizer, ByteBPETokenizer, CharTokenizer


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


def test_byte_bpe_round_trips_any_text():
    tokenizer = ByteBPETokenizer(vocab_size=300)
    tokenizer.train("To be, or not to be, that is the question. " * 20)
    text = "Whether 'tis nobler — in the mind — to suffer 🎭 naïve slings?"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_byte_bpe_learns_the_requested_number_of_merges():
    rng = random.Random(0)
    words = ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8))) for _ in range(2000)]
    tokenizer = ByteBPETokenizer(vocab_size=280)
    tokenizer.train(" ".join(words))

    assert tokenizer.vocab_size == 280
    assert tokenizer.total_vocab_size == 280 + len(tokenizer.special_tokens)


def test_byte_bpe_merges_frequent_words_into_single_tokens():
    tokenizer = ByteBPETokenizer(vocab_size=320)
    tokenizer.train(" thou art " * 100 + " thee " * 30)

    assert len(tokenizer.encode(" thou")) == 1
    assert len(tokenizer.encode(" xylophone")) > 1


def test_byte_bpe_save_and_load_keep_the_same_encoding(tmp_path):
    tokenizer = ByteBPETokenizer(vocab_size=300)
    tokenizer.train("Now is the winter of our discontent " * 30)
    tokenizer.save(tmp_path / "tokenizer.json")

    loaded = ByteBPETokenizer.load(tmp_path / "tokenizer.json")

    text = "Made glorious summer by this sun of York"
    assert loaded.encode(text) == tokenizer.encode(text)
