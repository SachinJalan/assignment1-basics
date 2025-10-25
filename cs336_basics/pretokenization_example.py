import os
from typing import BinaryIO
import regex as re
import multiprocessing
from collections import Counter, defaultdict
import json
import copy
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import regex as re  # IMPORTANT: use the 'regex' package (pip install regex)
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    logger.info(f"File size: {file_size} bytes, desired chunks: {desired_num_chunks}")

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    logger.info("Finding chunk boundaries...")
    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    final_boundaries = sorted(set(chunk_boundaries))
    logger.info(f"Found {len(final_boundaries)} chunk boundaries")
    return final_boundaries

# Your tokenizer pattern (supports \p{L} / \p{N}):
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
import os
import logging
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

# Use the third-party 'regex' library for \p{L}/\p{N}
import regex as re

logger = logging.getLogger(__name__)

# -- your find_chunk_boundaries(file, desired_num_chunks, split_special_token) stays the same --

def _worker_tokenize_count_from_range(
    file_path: str,
    start: int,
    end: int,
    special_tokens: list[str],
    utf8_errors: str = "ignore",
) -> dict[tuple[int, ...], int]:
    """Worker: read [start:end] from file_path, tokenize, return counts."""
    logger.info(f"Worker processing range [{start}:{end}] from {file_path}")
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pat = re.compile(PAT)

    # Compile splitter only if we have specials
    splitter = None
    if special_tokens:
        escaped = [re.escape(t) for t in special_tokens]
        splitter = re.compile("(" + "|".join(escaped) + ")")
        logger.debug(f"Worker compiled splitter for {len(special_tokens)} special tokens")

    counts: dict[tuple[int, ...], int] = defaultdict(int)

    with open(file_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)  # read exactly the slice
    chunk_text = chunk_bytes.decode("utf-8", errors=utf8_errors)
    logger.debug(f"Worker decoded {len(chunk_bytes)} bytes to {len(chunk_text)} characters")

    if splitter:
        pieces = splitter.split(chunk_text)
    else:
        pieces = [chunk_text]

    logger.debug(f"Worker split text into {len(pieces)} pieces")

    for ch in pieces:
        for m in pat.finditer(ch):
            tok = m.group(0)
            counts[tuple(tok.encode("utf-8"))] += 1
    
    logger.info(f"Worker completed range [{start}:{end}], found {len(counts)} unique tokens")
    return counts


def pre_tokenization_parallel(
    file_path: str,
    special_tokens: list[str],
    desired_num_chunks: int = os.cpu_count() or 4,
    split_special_token: bytes = b"<|endoftext|>",
    max_workers: int | None = None,
    utf8_errors: str = "ignore",
) -> dict[tuple[int, ...], int]:
    """
    Low-memory parallel tokenizer:
      - Finds byte boundaries aligned to split_special_token
      - Each worker re-opens the file and reads only its subrange
      - Merges per-chunk counts
    """
    logger.info("Starting parallel pre-tokenization (low-memory)")
    logger.info(f"File: {file_path}, desired chunks: {desired_num_chunks}, special tokens: {len(special_tokens)}")
    if max_workers is None:
        max_workers = desired_num_chunks
    logger.info(f"Using {max_workers} max workers")

    results = []
    with open(file_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, desired_num_chunks, split_special_token)

    if len(boundaries) < 2:
        logger.warning("Not enough boundaries found, returning empty dict")
        return {}

    logger.info(f"Found {len(boundaries)} boundaries, creating {len(boundaries)-1} chunks")
    futures = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i + 1]
            logger.debug(f"Submitting chunk {i}: [{start}:{end}] ({end-start} bytes)")
            futures.append(
                ex.submit(
                    _worker_tokenize_count_from_range,
                    file_path,
                    start,
                    end,
                    special_tokens,
                    utf8_errors,
                )
            )
        logger.info(f"Submitted {len(futures)} tasks, waiting for completion")
        for i, fut in enumerate(as_completed(futures)):
            result = fut.result()
            results.append(result)
            logger.debug(f"Completed task {i+1}/{len(futures)}, got {len(result)} unique tokens")

    # Merge dicts
    logger.info("Merging results from all workers")
    merged = Counter()
    for d in results:
        merged.update(d)
    merged = dict(merged)

    logger.info(f"Pre-tokenization completed, found {len(merged)} unique tokens")
    return merged

def pre_tokenization(input_chunk:str, special_tokens: list[str]) -> dict:
    logger.info("Starting pre-tokenization")
    pretokenized_dict = defaultdict(int)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pat=re.compile(PAT)
    escaped_tokens = [re.escape(token) for token in special_tokens]
    token_pattern = '|'.join(escaped_tokens)
    chunks = re.split(f"({token_pattern})", input_chunk)
    logger.info(f"Split input into {len(chunks)} chunks")
    
    for chunk in chunks:
        for m in pat.finditer(chunk):
            token = m.group(0)
            token_bytes= tuple(token.encode('utf-8'))
            pretokenized_dict[token_bytes] +=1
    
    logger.info(f"Pre-tokenization completed, found {len(pretokenized_dict)} unique tokens")
    return pretokenized_dict

def get_token_pair_freq_dict(pretokenized_dict: dict) -> tuple[dict,dict]:
    logger.info("Computing token pair frequencies")
    token_pair_dict= Counter()
    token_pair_word_dict = defaultdict(lambda: defaultdict(int))
    for word,freq in pretokenized_dict.items():
        for a,b in zip(word[:-1],word[1:]):
            token_pair_dict[(a,b)] += freq
            token_pair_word_dict[(a,b)][word]+=1
    logger.info(f"Found {len(token_pair_dict)} unique token pairs")
    return token_pair_dict, token_pair_word_dict

def modify_token_pair_freq_dict(pretokenized_dict: dict, keys_to_modify, token_pair_dict, token_pair_word_dict, old_pretokenized_dict, new_keys_to_modify) -> tuple[dict,dict]:
    logger.debug(f"Modifying token pair frequencies for {len(keys_to_modify)} old keys and {len(new_keys_to_modify)} new keys")
    for key in keys_to_modify:
        for a,b in zip(key[:-1],key[1:]):
            token_pair_dict[(a,b)] -= old_pretokenized_dict[key]
            if key in token_pair_word_dict[(a,b)]:
                token_pair_word_dict[(a,b)][key]-=1
    
    for key in new_keys_to_modify:
        for a,b in zip(key[:-1],key[1:]):
            token_pair_dict[(a,b)] += pretokenized_dict[key]
            token_pair_word_dict[(a,b)][key]+=1
    return token_pair_dict, token_pair_word_dict

def modify_pretokenized_dict(token_to_combine, new_token, keys_to_modify, pretokenized_dict)-> dict:
    logger.debug(f"Modifying pretokenized dict for {len(keys_to_modify)} keys")
    new_keys_to_modify = []
    for tokens in keys_to_modify:
        merged = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == token_to_combine:
                merged.append(new_token)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        pretokenized_dict[tuple(merged)] = pretokenized_dict.pop(tokens)
        new_keys_to_modify.append(tuple(merged))
    return pretokenized_dict, new_keys_to_modify


def train_bpe(input_path:str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int,bytes],list[tuple[bytes,bytes]]]:
    logger.info(f"Starting BPE training with vocab size {vocab_size} on file {input_path}")
    
    # with open(input_path, "r") as f:
    #     data=f.read()
    
    # logger.info(f"Loaded {len(data)} characters from input file")
    
    vocab = {i: bytes([i]) for i in range(256)}
    for i, spec_token in enumerate(special_tokens):
      vocab[255+i] = spec_token.encode('utf-8')
    
    logger.info(f"Initialized vocabulary with {len(vocab)} tokens (256 base + {len(special_tokens)} special)")
    
    combined_keys = []
    pretokenized_dict = pre_tokenization_parallel(file_path=input_path,special_tokens=special_tokens, desired_num_chunks=1000,max_workers=6)
    # pretokenized_dict = pre_tokenization(data,special_tokens=special_tokens)
    keys_to_modify = []
    max_key=None
    token_pair_dict, token_pair_word_dict = get_token_pair_freq_dict(pretokenized_dict=pretokenized_dict)
    while(len(vocab.keys())<vocab_size):
        max_key = max(token_pair_dict, key=lambda k: (token_pair_dict[k], k))
        new_vocab_key = max(vocab.keys())+1
        vocab[new_vocab_key] = vocab[max_key[0]]+vocab[max_key[1]]
        combined_keys.append(([vocab[max_key[0]]],vocab[max_key[1]]))
        keys_to_modify = [key for key,value in token_pair_word_dict[max_key].items() if value>0]
        old_pretokenized_dict = copy.copy(pretokenized_dict)
        pretokenized_dict,new_keys_to_modify = modify_pretokenized_dict(max_key, new_vocab_key, keys_to_modify, pretokenized_dict)
        token_pair_dict, token_pair_word_dict = modify_token_pair_freq_dict(pretokenized_dict=pretokenized_dict, keys_to_modify=keys_to_modify, new_keys_to_modify=new_keys_to_modify,token_pair_dict=token_pair_dict, token_pair_word_dict=token_pair_word_dict, old_pretokenized_dict=old_pretokenized_dict)
        del old_pretokenized_dict
        # print(pretokenized_dict)
    return vocab, combined_keys

## Usage

if __name__ == '__main__':
    vocab, combined_keys = train_bpe(input_path="/media/sachin/Expansion/ml-data/data/owt_train.txt", vocab_size=10000, special_tokens=['<|endoftext|>'])
    print(vocab)

    # Convert bytes to JSON-serializable lists of ints
    vocab_serializable = {k: list(v) for k, v in vocab.items()}  # keys will become JSON object keys (strings)

    combined_serializable = []
    for left_list, right in combined_keys:
        left_serialized = [list(x) for x in left_list]  # left_list is a list of bytes objects
        right_serialized = list(right)  # right is a bytes object
        combined_serializable.append([left_serialized, right_serialized])  # JSON array represents the tuple

    with open("vocab.json", "w", encoding="utf-8") as vf:
        json.dump(vocab_serializable, vf, indent=2)

    with open("combined_keys.json", "w", encoding="utf-8") as cf:
        json.dump(combined_serializable, cf, indent=2)

    print("Saved vocab.json and combined_keys.json")
# with open("data/TinyStoriesV2-GPT4-valid.txt", "rb") as f:
#     num_processes = 4
#     boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

#     # The following is a serial implementation, but you can parallelize this
#     # by sending each start/end pair to a set of processes.
#     for start, end in zip(boundaries[:-1], boundaries[1:]):
#         f.seek(start)
#         chunk = f.read(end - start).decode("utf-8", errors="ignore")
#         # Run pre-tokenization on your chunk and store the counts for each pre-token
#         pretokenized_dict= pre_tokenization(chunk)
#         print(pretokenized_dict)
#         # print(get_token_pair_freq_dict(pretokenized_dict=pretokenized_dict))
#         exit()
