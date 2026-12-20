import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.util import view_as_blocks


VISION_PATCH_COUNT = 256


@dataclass
class CacheValidityState:
    """Cross-step state for cache-validity gates (one instance per episode).

    ``step_index`` is the zero-based index of the next active control step.
    Per-patch vectors are indexed by patch id in the 16x16 visual grid.
    """

    step_index: int = 0
    attention_memory: torch.Tensor = field(
        default_factory=lambda: torch.zeros(VISION_PATCH_COUNT, dtype=torch.float32)
    )
    reuse_age: torch.Tensor = field(
        default_factory=lambda: torch.zeros(VISION_PATCH_COUNT, dtype=torch.int32)
    )


def get_pruning_locs(language_model):
    """Return the fork's sorted pruning layer indices."""
    decoder = (
        language_model.get_decoder()
        if hasattr(language_model, "get_decoder")
        else getattr(language_model, "model", None)
    )
    pruning_loc = getattr(decoder, "pruning_loc", None) if decoder is not None else None
    if pruning_loc is None:
        pruning_loc = getattr(language_model, "pruning_loc", None)
    if not pruning_loc:
        raise RuntimeError(
            "Could not find pruning_loc on the VLA language model; "
            "the VLA-Cache transformers fork is required."
        )
    return sorted(int(layer_idx) for layer_idx in pruning_loc)


def filter_reusable_by_lifetime(token_indices, state, max_reuse_steps):
    """Exclude candidates whose consecutive actual-reuse age reached the limit."""
    return [
        int(token_idx)
        for token_idx in token_indices
        if int(state.reuse_age[int(token_idx) - 1]) < max_reuse_steps
    ]


def update_attention_memory(state, multihead_attention, decay=0.8, top_k=120):
    """Decay cross-step attention memory and mark the current attended top-k patches."""
    state.attention_memory.mul_(decay)
    attn_score = token_attention_merge(multihead_attention)
    top_patch_ids = get_top_attention_patches(attn_score, top_k=top_k)
    if top_patch_ids:
        index = torch.tensor(
            top_patch_ids, dtype=torch.long, device=state.attention_memory.device
        )
        state.attention_memory[index] = 1.0


def filter_reusable_by_attention_memory(token_indices, state, threshold):
    """Exclude candidates whose cross-step attention memory is still above threshold."""
    return [
        int(token_idx)
        for token_idx in token_indices
        if float(state.attention_memory[int(token_idx) - 1]) < threshold
    ]


def get_skipped_prefix_len(num_candidates, layer_reuse_proportions, pruning_locs):
    """Mirror the fork pruning loop and return the skipped prefix length.

    The fork only ever skips prefixes of the sorted reusable-token list, and only
    accepts a layer's prefix when its length does not shrink relative to the last
    accepted prefix. This helper reproduces that logic outside the model forward.
    """
    if num_candidates <= 0:
        return 0

    last_selected_len = None
    for layer_idx in sorted(int(layer_idx) for layer_idx in pruning_locs):
        value = layer_reuse_proportions[layer_idx]
        proportion = float(value.item()) if hasattr(value, "item") else float(value)
        top_k = max(1, int(proportion * num_candidates))
        selected_len = min(top_k, num_candidates)
        if last_selected_len is None or last_selected_len <= selected_len:
            last_selected_len = selected_len
    return last_selected_len if last_selected_len is not None else 0


def update_reuse_age(state, reusable_token_ids, skipped_prefix_len):
    """Increment age for actually skipped tokens and reset all other patches."""
    previous_age = state.reuse_age.clone()
    state.reuse_age.zero_()
    if skipped_prefix_len <= 0:
        return

    patch_ids = [int(token_idx) - 1 for token_idx in reusable_token_ids[:skipped_prefix_len]]
    index = torch.tensor(patch_ids, dtype=torch.long, device=previous_age.device)
    state.reuse_age[index] = previous_age[index] + 1


@torch.no_grad()
def get_layer_mask_schedule(multihead_attention, apply_weighted_growth=True, growth_factor=0.55):
    """
    Computes per-layer reuse proportions based on normalized attention entropy.

    Args:
        multihead_attention (List[Tensor]): Attention maps per layer (shape: [1, heads, tokens, tokens]).
        apply_weighted_growth (bool): Whether to smooth upward deltas.
        growth_factor (float): Weight for smoothing.

    Returns:
        torch.Tensor: Layer-wise reuse proportions, shape (num_layers - 1,).
    """
    device = multihead_attention[0].device
    entropies = []
    
    for attn in multihead_attention[:-1]:
        attn = attn.mean(dim=1)[0]
        attn /= attn.sum(dim=-1, keepdim=True) + 1e-10
        attn = torch.nan_to_num(attn, nan=0.0)
        token_entropy = -torch.sum(attn * torch.log(attn + 1e-10), dim=-1)
        entropies.append(token_entropy.mean())

    entropies = torch.stack(entropies)
    norm_entropy = (entropies - entropies.min()) / (entropies.max() - entropies.min() + 1e-10)
    reuse = 1.0 - norm_entropy

    if apply_weighted_growth:
        reuse = reuse.tolist()
        for i in range(1, len(reuse)):
            delta = reuse[i] - reuse[i - 1]
            if delta > 0:
                reuse[i] = reuse[i - 1] + delta * growth_factor
        reuse = torch.tensor(reuse, dtype=torch.float32, device=device)

    return reuse

def patchify(image, patch_size=14):
    """
    Converts an image into non-overlapping patches.
    """
    image = np.array(image)
    assert image.shape[0] % patch_size == 0 and image.shape[1] % patch_size == 0, "Image dimensions must be divisible by patch size."

    if image.ndim == 3:
        blocks = view_as_blocks(image, block_shape=(patch_size, patch_size, image.shape[2]))
    else:
        blocks = view_as_blocks(image, block_shape=(patch_size, patch_size))

    patches = blocks.reshape(-1, patch_size, patch_size, image.shape[2]) if image.ndim == 3 else blocks.reshape(-1, patch_size, patch_size)
    return patches

def calculate_patch_similarity(patches1, patches2):
    """
    Computes cosine similarity between two sets of patches.
    """
    flat1 = patches1.reshape(len(patches1), -1).astype(np.float32)
    flat2 = patches2.reshape(len(patches2), -1).astype(np.float32)
    
    norm1 = np.linalg.norm(flat1, axis=1)
    norm2 = np.linalg.norm(flat2, axis=1)
    
    dot = np.sum(flat1 * flat2, axis=1)
    cosine_sim = dot / (norm1 * norm2 + 1e-8)
    return cosine_sim

def find_static_patches(img_0, img_1, patch_size=14, top_k=150, sim_threshold=0.996):
    """
    Identifies significant patches with high similarity across two images.
    """
    patches1 = patchify(img_0, patch_size)
    patches2 = patchify(img_1, patch_size)

    similarity = calculate_patch_similarity(patches1, patches2)
    grid_size = 224 // patch_size
    similarity_2d = similarity.reshape(grid_size, grid_size)

    patch_scores = [(i * grid_size + j, similarity_2d[i, j])
                    for i in range(grid_size) for j in range(grid_size)
                    if similarity_2d[i, j] >= sim_threshold]

    patch_scores.sort(key=lambda x: x[1], reverse=True)
    top_patch_ids = [idx for idx, _ in patch_scores[:top_k]]
    return top_patch_ids

@torch.no_grad()
def token_attention_merge(multihead_attention, layer_id=15):
    """
    Computes mean attention from text tokens to vision tokens.
    """
    attn_map = multihead_attention[layer_id].to(torch.float32).squeeze(0).mean(dim=0)

    v_token_start = 1
    v_token_end = v_token_start + 256
    t_token_start = v_token_end
    t_token_end = t_token_start + 35

    attention_pos = multihead_attention[-1]
    text_mask = (attention_pos >= t_token_start) & (attention_pos < t_token_end)

    relation = attn_map[text_mask, v_token_start:v_token_end]
    return relation.mean(dim=0).cpu()

def get_top_attention_patches(attn_scores, top_k=120):
    """
    Selects top-k patch indices based on attention scores.
    """
    attn_scores = attn_scores.cpu().numpy() if isinstance(attn_scores, torch.Tensor) else attn_scores
    attn = attn_scores.reshape(16, 16)
    attn_resized = cv2.resize(attn, (16, 16))

    flat = [(i * 16 + j, attn_resized[i, j]) for i in range(16) for j in range(16)]
    flat.sort(key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in flat[:top_k]]

def draw_patches_overlay(image, patch_groups, patch_size=14, alpha=0.4):
    """
    Draws colored overlays on image for different patch groups.
    """
    image = image.convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    width = image.size[0]
    num_patches = width // patch_size

    for patch_list, color in patch_groups:
        for pid in patch_list:
            i, j = divmod(pid, num_patches)
            top_left = (j * patch_size, i * patch_size)
            bottom_right = ((j + 1) * patch_size, (i + 1) * patch_size)
            draw.rectangle([top_left, bottom_right], fill=color + (int(255 * alpha),))

    return Image.alpha_composite(image, overlay).convert("RGB")

def visualize_significant_patches_mask(image, patch_ids, patch_size=14, alpha=0.5, color=(255, 255, 255)):
    """
    Highlights specified patches with semi-transparent overlay.
    """
    overlay_group = [(patch_ids, color)]
    return draw_patches_overlay(image, overlay_group, patch_size, alpha)

def task_relevant_selection(multihead_attention, image, significant_patches, top_k=120):
    """
    Highlights and compares significant patches with top attention patches.
    """
    attn_score = token_attention_merge(multihead_attention)
    top_patches = get_top_attention_patches(attn_score, top_k)

    only_significant = set(significant_patches) - set(top_patches)
    only_top = set(top_patches) - set(significant_patches)
    overlap = set(significant_patches) & set(top_patches)

    patch_groups = [
        (significant_patches, (15, 67, 223)),
        (top_patches, (254, 55, 13)),
        (only_significant, (40, 116, 166)),
        (only_top, (241, 196, 15)),
        (overlap, (231, 76, 60)),
    ]

    result_image = draw_patches_overlay(image, patch_groups, patch_size=14, alpha=0.4)

    v_token_start = 1
    remaining = sorted([pid + v_token_start for pid in only_significant])

    return np.array(result_image), remaining
