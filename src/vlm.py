"""Shared VLM helpers for non-handwritten and handwritten RUKOPYS region recognition."""
import math
import re
import unicodedata
from contextlib import nullcontext
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torchvision.transforms import ColorJitter, GaussianBlur, RandomApply
from transformers import AutoModelForImageTextToText, AutoProcessor

from htr import APOSTROPHES, ROOT, cer, cer_interval, wer

Image.MAX_IMAGE_PIXELS = None

VLM_CROP_DIR = ROOT / 'data/vlm_crops'
EXTRA_SILVER_MANIFEST = ROOT / 'data/splits/vlm_extra_silver.csv'

NON_HW_TYPES = ('formula', 'printed', 'annotation', 'table')
TEXT_TYPES = ('handwritten', 'formula', 'printed', 'annotation', 'table')
EMPTY_TYPES = ('image', 'graph')

# Pinned ungated Hugging Face checkpoints verified against transformers 5.20.2.
VLM_MODELS = {
    'qwen35-9b': dict(
        id='Qwen/Qwen3.5-9B',
        revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        family='qwen3_5',
        enable_thinking_arg=True,
        lora_targets=[
            'q_proj', 'k_proj', 'v_proj', 'o_proj',
            'gate_proj', 'up_proj', 'down_proj',
            'in_proj_qkv', 'in_proj_z', 'out_proj',
            'qkv', 'proj', 'linear_fc1', 'linear_fc2',
        ],
    ),
    'qwen3-vl-8b': dict(
        id='Qwen/Qwen3-VL-8B-Instruct',
        revision='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
        family='qwen3_vl',
        enable_thinking_arg=False,
        lora_targets=[
            'q_proj', 'k_proj', 'v_proj', 'o_proj',
            'gate_proj', 'up_proj', 'down_proj',
            'qkv', 'proj', 'linear_fc1', 'linear_fc2',
        ],
    ),
    'qwen35-4b': dict(
        id='Qwen/Qwen3.5-4B',
        revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
        family='qwen3_5',
        enable_thinking_arg=True,
        lora_targets=[
            'q_proj', 'k_proj', 'v_proj', 'o_proj',
            'gate_proj', 'up_proj', 'down_proj',
            'in_proj_qkv', 'in_proj_z', 'out_proj',
            'qkv', 'proj', 'linear_fc1', 'linear_fc2',
        ],
    ),
    'internvl35-8b': dict(
        id='OpenGVLab/InternVL3_5-8B-HF',
        revision='741a7d03020411e666c6109218ab71e08151ef86',
        family='internvl',
        enable_thinking_arg=False,
        lora_targets=[
            'q_proj', 'k_proj', 'v_proj', 'o_proj',
            'gate_proj', 'up_proj', 'down_proj',
            'fc1', 'fc2', 'linear_1', 'linear_2', 'projection_layer',
        ],
    ),
}

PROMPTS = {
    'formula': (
        'Transcribe this mathematical or chemical formula crop into exact LaTeX/text as written. '
        'Output only the formula.'
    ),
    'printed': (
        'Transcribe all printed text in this image crop exactly as written. '
        'Output only the transcription.'
    ),
    'annotation': (
        'Transcribe this short handwritten margin note, date, grade, or symbol crop exactly as written. '
        'Output only the transcription.'
    ),
    'table': (
        'Transcribe this table crop as pipe-separated rows (cells separated by " | ", one row per line, '
        'no Markdown separator line). Output only the table.'
    ),
    'handwritten': (
        'Transcribe this Ukrainian handwritten line crop exactly as written. '
        'Output only the transcription.'
    ),
}

# Max pixel budgets per crop type (preserves native aspect ratio; tables/formulas get more pixels).
MAX_PIXELS_BY_TYPE = {
    'table': 1_048_576,
    'formula': 524_288,
    'printed': 327_680,
    'annotation': 262_144,
    'handwritten': 327_680,
}

MAX_NEW_TOKENS_BY_TYPE = {
    'table': 512,
    'formula': 256,
    'printed': 192,
    'annotation': 96,
    'handwritten': 160,
}

# Handles both `~~old~~{new}` and `~~old~~ {new}` (the space variant seen in 2% of silver targets).
STRIKE_RE = re.compile(r'~~(.*?)~~(?:\s*\{([^{}]*)\})?', re.S)
MD_SEP_ROW = re.compile(r'^[\s|:\-]+$')


def clean_region_text(text, region_type):
    """Type-aware target cleaning for RUKOPYS regions, or None if the region should be skipped.

    Preserves newlines for `table`, preserves LaTeX `{...}` for `formula`, handles strikeout
    corrections with optional space (`~~old~~ {new}`), and skips `[illegible]` regions.
    """
    if not text or '[illegible]' in text:
        return None
    text = STRIKE_RE.sub(lambda m: m.group(2) or '', text)
    if '~~' in text:
        return None
    if region_type != 'formula' and '~' in text:
        return None
    text = unicodedata.normalize('NFC', text).translate(APOSTROPHES).replace('\u200b', '')
    if region_type == 'table':
        lines = []
        for raw_line in text.replace('\r\n', '\n').replace('\r', '\n').split('\n'):
            line = ' '.join(raw_line.split())
            if line:
                lines.append(line)
        return '\n'.join(lines) or None
    text = ' '.join(text.split())
    return text or None


def normalize_prediction(text, region_type):
    """Normalize model output consistently with `clean_region_text` without dropping empty strings."""
    if not text:
        return ''
    text = unicodedata.normalize('NFC', text).translate(APOSTROPHES).replace('\u200b', '')
    if region_type == 'table':
        lines = []
        for raw_line in text.replace('\r\n', '\n').replace('\r', '\n').split('\n'):
            line = ' '.join(raw_line.split())
            if line and not MD_SEP_ROW.match(line):
                lines.append(line)
        return '\n'.join(lines)
    return ' '.join(text.split())


def drop_overlong_targets(frame, tokenizer):
    """Drop rows whose target (+ end token) exceeds its type's generation cap.

    The model can never emit such targets at inference, and the few that exist are long silver tables
    that dominate peak VRAM. Returns `(kept_frame, dropped_counts_by_type)`.
    """
    lengths = [len(tokenizer.encode(str(t), add_special_tokens=False)) + 1 for t in frame['target']]
    caps = frame['region_type'].map(MAX_NEW_TOKENS_BY_TYPE).fillna(160).astype(int)
    over = pd.Series(lengths, index=frame.index) > caps
    dropped = frame.loc[over, 'region_type'].value_counts().sort_index().to_dict()
    return frame.loc[~over].reset_index(drop=True), {k: int(v) for k, v in dropped.items()}


def resize_crop(image, region_type, *, max_pixels=None, min_side=32):
    """Resize a PIL RGB crop while preserving aspect ratio, ensuring min_side >= 32 and bounded pixels."""
    im = image.convert('RGB')
    w, h = im.size
    if w <= 0 or h <= 0:
        raise ValueError(f'Invalid crop size: {(w, h)}')
    limit = max_pixels or MAX_PIXELS_BY_TYPE.get(region_type, 327_680)
    if min(w, h) < min_side:
        scale = min_side / min(w, h)
        w, h = max(min_side, round(w * scale)), max(min_side, round(h * scale))
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    if w * h > limit:
        scale = math.sqrt(limit / (w * h))
        nw, nh = max(min_side, round(w * scale)), max(min_side, round(h * scale))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    return im


def build_messages(image, region_type, target=None):
    prompt = PROMPTS[region_type]
    msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
    if target is not None:
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': target}]})
    return msgs


def template_kwargs(model_key):
    spec = VLM_MODELS[model_key]
    return {'enable_thinking': False} if spec['enable_thinking_arg'] else {}


def assistant_prefix_ids(processor, model_key):
    """Exact token IDs immediately preceding assistant response text for response-only loss masking."""
    extra = template_kwargs(model_key)
    dummy_user = [{'role': 'user', 'content': [{'type': 'text', 'text': 'X'}]}]
    prompt_str = processor.apply_chat_template(dummy_user, tokenize=False, add_generation_prompt=True, **extra)
    user_only = processor.apply_chat_template(dummy_user, tokenize=False, add_generation_prompt=False, **extra)
    if not prompt_str.startswith(user_only):
        raise ValueError(f'Unexpected chat template structure for {model_key}')
    suffix = prompt_str[len(user_only):]
    ids = processor.tokenizer.encode(suffix, add_special_tokens=False)
    if not ids:
        raise ValueError(f'Empty assistant prefix for {model_key}')
    return ids


def find_subsequence_end(seq, pattern):
    """Index right after the LAST occurrence of `pattern` in 1D list `seq`, or -1 if missing."""
    n, m = len(seq), len(pattern)
    for start in range(n - m, -1, -1):
        if seq[start:start + m] == pattern:
            return start + m
    return -1


def response_only_loss(model, batch):
    """Causal-LM loss computed from logits of the supervised (response) span only.

    The default forward computes logits for every position (image + prompt tokens included) over a
    248k vocabulary and upcasts them to fp32, which costs ~5.6 GiB for a batch of 4 large tables.
    Here `logits_to_keep` limits the LM head to the tail that contains all supervised tokens. The loss
    is the mean over supervised tokens, identical to the transformers default.
    """
    labels = batch['labels']
    inputs = {k: v for k, v in batch.items() if k != 'labels'}
    supervised = labels != -100
    if not supervised.any():
        raise RuntimeError('Batch has no supervised tokens')
    seq_len = labels.shape[1]
    first = int(supervised.float().argmax(dim=1)[supervised.any(dim=1)].min())
    keep = seq_len - first + 1  # logits at position first-1 predict the first supervised token
    logits = model(**inputs, logits_to_keep=keep).logits  # (B, keep, V) for positions seq_len-keep..seq_len-1
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, seq_len - keep + 1:]
    return torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1), ignore_index=-100
    )


def stop_token_ids(processor):
    """End-of-turn ids for generation. Qwen3.5 ships no generation_config.json, so `generate` would
    otherwise not stop at `<|im_end|>` and run on into a hallucinated next turn until max_new_tokens."""
    tok = processor.tokenizer
    ids = []
    for token in ('<|im_end|>', '<|endoftext|>', tok.eos_token):
        tid = tok.convert_tokens_to_ids(token) if token else None
        if isinstance(tid, int) and tid != tok.unk_token_id and tid not in ids:
            ids.append(tid)
    if not ids:
        raise ValueError('No end-of-turn token found in tokenizer')
    return ids


class CropAugment:
    """Mild photometric jitter + rare light blur that preserves text geometry and reading direction."""

    def __init__(self):
        self.color = RandomApply([ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1)], p=0.5)
        self.blur = RandomApply([GaussianBlur(3, sigma=(0.25, 0.55))], p=0.1)

    def __call__(self, image):
        return self.blur(self.color(image))


class VLMCropDataset(torch.utils.data.Dataset):
    def __init__(self, frame, crop_root, *, augment=False, max_pixels_override=None):
        self.crop_root = Path(crop_root)
        self.paths = [self.crop_root / p for p in frame['crop_path']]
        self.types = list(frame['region_type'])
        self.targets = list(frame['target'])
        self.augment = CropAugment() if augment else None
        self.max_pixels_override = max_pixels_override

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        region_type = self.types[index]
        with Image.open(self.paths[index]) as im:
            crop = resize_crop(im, region_type, max_pixels=self.max_pixels_override)
        if self.augment is not None:
            crop = self.augment(crop)
        return crop, region_type, str(self.targets[index])


class VLMCollator:
    """Batches variable-aspect-ratio crops with response-only SFT label masking."""

    def __init__(self, processor, model_key):
        self.processor = processor
        self.model_key = model_key
        self.extra = template_kwargs(model_key)
        self.prefix_ids = assistant_prefix_ids(processor, model_key)

    def __call__(self, batch):
        # Left padding (as in generation): every response ends at the last position, so the loss only
        # needs logits for the final max-response-length positions (see response_only_loss).
        self.processor.tokenizer.padding_side = 'left'
        messages = [build_messages(img, rtype, target) for img, rtype, target in batch]
        encoded = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors='pt',
            processor_kwargs={'padding': True},
            **self.extra,
        )
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']
        labels = input_ids.clone()
        for i in range(len(batch)):
            seq = input_ids[i].tolist()
            end = find_subsequence_end(seq, self.prefix_ids)
            if end < 0:
                raise RuntimeError(f'Assistant prefix tokens not found in sequence for {self.model_key}')
            labels[i, :end] = -100
            labels[i, attention_mask[i] == 0] = -100
        encoded['labels'] = labels
        return encoded


def load_processor(model_key):
    spec = VLM_MODELS[model_key]
    return AutoProcessor.from_pretrained(spec['id'], revision=spec['revision'])


def load_vlm(
    model_key,
    *,
    adapter=None,
    device='cuda',
    bf16=True,
    for_training=False,
    lora_r=32,
    lora_alpha=64,
    lora_dropout=0.05,
):
    """Load pinned base VLM + processor, optionally wrapped with a fresh or resumed PEFT LoRA adapter."""
    spec = VLM_MODELS[model_key]
    dtype = torch.bfloat16 if (bf16 and torch.device(device).type == 'cuda') else torch.float32
    processor = load_processor(model_key)
    model = AutoModelForImageTextToText.from_pretrained(
        spec['id'],
        revision=spec['revision'],
        dtype=dtype,
        attn_implementation='sdpa',
    )
    if for_training:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        if adapter is not None:
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=spec['lora_targets'],
                lora_dropout=lora_dropout,
                bias='none',
                task_type='CAUSAL_LM',
            )
            model = get_peft_model(model, lora_cfg)
    elif adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.to(device)
    return processor, model


@torch.no_grad()
def predict_crops(
    model,
    processor,
    model_key,
    frame,
    crop_root,
    *,
    batch_size=8,
    max_new_tokens=None,
    bf16=True,
    max_pixels_override=None,
    log_every=100,
):
    """Run batched greedy generation on a DataFrame of crops (`crop_path`, `region_type`)."""
    device = next(model.parameters()).device
    was_training = model.training
    prev_cache = getattr(model.config, 'use_cache', True)
    model.eval()
    model.config.use_cache = True
    processor.tokenizer.padding_side = 'left'
    extra = template_kwargs(model_key)
    crop_root = Path(crop_root)
    paths = [crop_root / p for p in frame['crop_path']]
    types = list(frame['region_type'])
    n = len(paths)
    predictions = []
    amp = torch.autocast('cuda', dtype=torch.bfloat16) if (bf16 and device.type == 'cuda') else nullcontext()

    for start in range(0, n, batch_size):
        batch_paths = paths[start:start + batch_size]
        batch_types = types[start:start + batch_size]
        images = []
        for path, rtype in zip(batch_paths, batch_types):
            with Image.open(path) as im:
                images.append(resize_crop(im, rtype, max_pixels=max_pixels_override))
        messages = [build_messages(img, rtype) for img, rtype in zip(images, batch_types)]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors='pt',
            processor_kwargs={'padding': True},
            **extra,
        )
        inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        prompt_len = inputs['input_ids'].shape[1]
        step_max = max_new_tokens or max(MAX_NEW_TOKENS_BY_TYPE.get(t, 160) for t in batch_types)
        with amp:
            generated = model.generate(
                **inputs,
                max_new_tokens=step_max,
                do_sample=False,
                use_cache=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=stop_token_ids(processor),
            )
        new_tokens = generated[:, prompt_len:]
        decoded = processor.batch_decode(new_tokens, skip_special_tokens=True)
        for text, rtype in zip(decoded, batch_types):
            predictions.append(normalize_prediction(text, rtype))
        if log_every and (len(predictions) == n or (start // batch_size + 1) % max(1, log_every // max(1, batch_size)) == 0):
            print(f'  decoded {len(predictions):,}/{n:,}', flush=True)

    model.config.use_cache = prev_cache
    if was_training:
        model.train()
    return predictions


@torch.no_grad()
def predict_pil_crops(model, processor, model_key, images, region_types, *, batch_size=8, bf16=True):
    """Run batched greedy generation on in-memory PIL images + region types (for page pipeline)."""
    device = next(model.parameters()).device
    model.eval()
    model.config.use_cache = True
    processor.tokenizer.padding_side = 'left'
    extra = template_kwargs(model_key)
    amp = torch.autocast('cuda', dtype=torch.bfloat16) if (bf16 and device.type == 'cuda') else nullcontext()
    out = []
    for start in range(0, len(images), batch_size):
        b_imgs = [resize_crop(im, rt) for im, rt in zip(images[start:start + batch_size], region_types[start:start + batch_size])]
        b_types = region_types[start:start + batch_size]
        messages = [build_messages(im, rt) for im, rt in zip(b_imgs, b_types)]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors='pt',
            processor_kwargs={'padding': True},
            **extra,
        )
        inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        prompt_len = inputs['input_ids'].shape[1]
        step_max = max(MAX_NEW_TOKENS_BY_TYPE.get(t, 160) for t in b_types)
        with amp:
            generated = model.generate(
                **inputs,
                max_new_tokens=step_max,
                do_sample=False,
                use_cache=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=stop_token_ids(processor),
            )
        decoded = processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
        out.extend(normalize_prediction(t, rt) for t, rt in zip(decoded, b_types))
    return out


def char_edit_errors(ref, hyp):
    if not ref or not hyp:
        return len(ref) + len(hyp)
    m = jiwer.process_characters(ref, hyp)
    return m.substitutions + m.deletions + m.insertions


def score_predictions(frame, pred_col='prediction'):
    """Compute overall, per-type, and per-source CER/WER with page-bootstrap 95% intervals."""
    df = frame.copy()
    df['target'] = df['target'].fillna('').astype(str)
    df[pred_col] = df[pred_col].fillna('').astype(str)
    df['chars'] = df['target'].str.len()
    df['char_errors'] = [char_edit_errors(r, h) for r, h in zip(df['target'], df[pred_col])]

    def summarize(group):
        refs, hyps = group['target'].tolist(), group[pred_col].tolist()
        total_chars = int(group['chars'].sum())
        total_errs = int(group['char_errors'].sum())
        out = dict(
            count=int(len(group)),
            pages=int(group['page_id'].nunique()) if 'page_id' in group.columns else 0,
            chars=total_chars,
            char_errors=total_errs,
            cer=float(total_errs / total_chars) if total_chars > 0 else 0.0,
            wer=float(wer(refs, hyps)) if refs else 0.0,
            exact_match=float(np.mean([r == h for r, h in zip(refs, hyps)])) if refs else 0.0,
        )
        if 'page_id' in group.columns and group['page_id'].nunique() >= 2 and total_chars > 0:
            lo, hi = cer_interval(group)
            out['cer_ci95'] = [float(lo), float(hi)]
        return out

    by_type = {rtype: summarize(g) for rtype, g in df.groupby('region_type', sort=True)}
    by_source = {src: summarize(g) for src, g in df.groupby('source', sort=True)} if 'source' in df.columns else {}
    overall = summarize(df)
    # Selection metric for non-HW balances overall micro CER with reliable per-type macro CER
    # (types with >= 10 validation regions so the 3 printed val crops do not add selection noise).
    reliable_types = [t for t, s in by_type.items() if s['count'] >= 10]
    macro_reliable = float(np.mean([by_type[t]['cer'] for t in reliable_types])) if reliable_types else overall['cer']
    macro_all = float(np.mean([s['cer'] for s in by_type.values()])) if by_type else overall['cer']
    selection_cer = 0.5 * overall['cer'] + 0.5 * macro_reliable if len(by_type) > 1 else overall['cer']

    return dict(
        overall=overall,
        macro_cer_all=macro_all,
        macro_cer_reliable=macro_reliable,
        reliable_types=reliable_types,
        selection_cer=float(selection_cer),
        by_type=by_type,
        by_source=by_source,
    )
