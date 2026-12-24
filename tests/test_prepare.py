from multiprocessing import Pool

from data.prepare import _encode_documents, _start_worker, ngrams
from data.tokenizer import ByteBPETokenizer

HELD_OUT = "Full fathom five thy father lies; of his bones are coral made; those are pearls that were his eyes"


def test_overlap_is_found_in_other_processes(tmp_path) -> None:
    tokenizer = ByteBPETokenizer(300)
    tokenizer.train("a few words to learn some merges from")
    tokenizer.save(tmp_path / "tokenizer.json")
    documents = ["A page quoting the song: " + HELD_OUT + ".", "A page about something else entirely."]

    # workers are separate processes, which is where a salted hash() would stop matching
    with Pool(2, initializer=_start_worker, initargs=(str(tmp_path / "tokenizer.json"), ngrams(HELD_OUT))) as pool:
        (ids, dropped), = pool.map(_encode_documents, [documents])

    assert dropped == 1
    assert tokenizer.decode(ids.tolist()) == documents[1]


def test_short_overlaps_are_allowed() -> None:
    assert not ngrams("those are pearls that were his eyes") & ngrams(HELD_OUT)
