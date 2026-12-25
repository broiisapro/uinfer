# Epic 09 — The language model inside VibeVoice

## Goal

Run the language model of a speech model, and show that its results match the official code. VibeVoice-Realtime-0.5B
from Microsoft turns text into speech, and its language model is built from Qwen2.5 layers. Only that part runs
here: **μInfer doesn't produce speech.**

| PR | Delivered |
|---|---|
| #164 | Hidden states, input vectors, decoders inside larger checkpoints, `uinfer dump-hidden` |
| #171 | `uinfer-parity --check hidden` and the reference from the official code |

## How it works

### Two decoders in a row

| Part of the checkpoint | Layers | Input | Final norm |
|---|---|---|---|
| `model.language_model.` | 4 | token ids | no |
| `model.tts_language_model.` | 20 | the first decoder's states plus a type vector | yes |

The type vector says for every position whether it is text or speech. The comparison uses text only. The states after
the second decoder are what the speech part of the model would go on with.

### What the engine needed (#164)

- **`LoadOptions::tensor_prefix`** loads one decoder from a larger file. It takes the place of the leading `model.` in
  the tensor names. The number of layers is counted in the file, because `config.json` gives only the total of 24. The
  other sizes come from its `decoder_config`.
- **`forward_hidden`** returns the states after the last layer instead of logits. These decoders have no output layer,
  so asking for logits is an error.
- **`forward_embeddings`** starts from vectors instead of token ids. The second decoder needs that.

## How to repeat it

```
UINFER_MODEL_DIR=~/.cache/uinfer-models ./scripts/fetch_model.sh --with vibevoice-rt
uv run --script python/uinfer_validate/hidden_ref.py --model ~/.cache/uinfer-models/VibeVoice-Realtime-0.5B
uv run --project python uinfer-parity --model ~/.cache/uinfer-models/VibeVoice-Realtime-0.5B \
    --engine build/release/bin/uinfer --check hidden --backends ref,neon
```

`hidden_ref.py` runs the official package, pinned to a commit, in float32 on the CPU. It has its own dependencies,
because the package needs an older version of transformers. The checksums of its results are committed in
`vibevoice_hidden_summary.json`, and the check refuses other reference files.

## Results

Three fixed prompts, with the engine's own states from the first decoder as input of the second (#171):

```
HIDDEN PASS max_abs_diff=0.000449538 backend=ref
HIDDEN REPORT first_decoder_position_0=0.000854492 backend=ref (no limit)
HIDDEN PASS max_abs_diff=0.000414252 backend=neon
HIDDEN REPORT first_decoder_position_0=0.0012207 backend=neon (no limit)
```

The limit is `HIDDEN_MAX_ABS`, 0.001. It covers the final states, and the first decoder at every position except 0.

**Why position 0 of the first decoder has no limit.** The values there reach 1,709, and float32 itself is not that
exact: the official code differs from its own float64 result by 0.00148. The difference is printed, so it can be seen.

## How it is checked without the model

- `HiddenStates.TwoPrefixedDecodersMatchTheWholeModel` cuts the tiny model into two decoders and gets the states of
  the whole one.
- `HiddenStates.EmbeddingsTakeThePlaceOfTheLookup` compares bits.
- `HiddenStates.WrongPrefixesAndTensorsAreNamed` checks the errors.

## Known limits

- The speech parts are missing: the diffusion head, the audio decoder and the voices.
- The comparison covers text positions only, in prompts of 16, 64 and 256 tokens, in f32.
- Metal gives no hidden states.
- Microsoft's model card limits the model to research. The weights are downloaded only with
  `--with vibevoice-rt` and are not part of this repository.
