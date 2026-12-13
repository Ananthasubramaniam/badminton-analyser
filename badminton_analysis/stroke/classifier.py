"""CPU-only inference wrapper for the official BST checkpoint."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .bst import BST_0
from .features import (
    FINE_CLASS_NAMES,
    FINE_CLASS_DISPLAY_NAMES,
    OTHER_CATEGORY,
    SHOT_CATEGORIES,
    UNKNOWN_CATEGORY,
    fine_index_to_category,
)

DEFAULT_CHECKPOINT = (
    "weights/bst_0_JnB_bone_between_2_hits_with_max_limits_seq_100_2.pt"
)


@dataclass
class StrokePrediction:
    category: str
    fine_label: str
    fine_index: int
    confidence: float
    category_confidence: float
    probabilities: Dict[str, float]
    fine_probabilities: Dict[str, float]
    source: str = "bst"

    def as_dict(self) -> dict:
        return {
            "category": self.category,
            "fine_label": self.fine_label,
            "fine_index": self.fine_index,
            "confidence": round(float(self.confidence), 6),
            "category_confidence": round(float(self.category_confidence), 6),
            "probabilities": {
                key: round(float(value), 6)
                for key, value in self.probabilities.items()
            },
            "fine_probabilities": {
                key: round(float(value), 6)
                for key, value in self.fine_probabilities.items()
            },
            "source": self.source,
        }


class StrokeClassifier:
    """Load and run ``BST_0`` on prepared ShuttleSet-style sequences."""

    def __init__(self, checkpoint_path: str = DEFAULT_CHECKPOINT, device: str = "cpu"):
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"BST checkpoint not found: {checkpoint_path}")

        self.checkpoint_path = str(path)
        self.device = torch.device(device)
        self.torch_threads = max(1, min(4, torch.get_num_threads()))
        torch.set_num_threads(self.torch_threads)

        self.model = BST_0(
            in_dim=72,
            seq_len=100,
            n_class=35,
            n_people=2,
            d_model=100,
            d_head=128,
            n_head=6,
            depth_tem=2,
            depth_inter=1,
            drop_p=0.3,
            mlp_d_scale=4,
            tcn_kernel_size=5,
        )

        try:
            state_dict = torch.load(
                str(path), map_location=self.device, weights_only=True
            )
        except TypeError:
            state_dict = torch.load(str(path), map_location=self.device)

        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        model_keys = set(self.model.state_dict().keys())
        checkpoint_keys = set(state_dict.keys())
        if model_keys != checkpoint_keys:
            missing = sorted(model_keys - checkpoint_keys)[:8]
            unexpected = sorted(checkpoint_keys - model_keys)[:8]
            raise RuntimeError(
                "BST checkpoint does not match BST_0 architecture. "
                f"Missing keys: {missing}; unexpected keys: {unexpected}"
            )

        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

        head_weight = state_dict.get("mlp_head.mlp.mlp.3.weight")
        if head_weight is not None and tuple(head_weight.shape) != (35, 400):
            raise RuntimeError(
                f"Unexpected BST head shape {tuple(head_weight.shape)}; expected (35, 400)"
            )
        self.n_classes = 35
        self.class_names = FINE_CLASS_NAMES
        self.class_display_names = FINE_CLASS_DISPLAY_NAMES
        self.categories = tuple(SHOT_CATEGORIES) + (OTHER_CATEGORY, UNKNOWN_CATEGORY)

    @torch.no_grad()
    def predict_batch(
        self,
        human_pose: np.ndarray,
        shuttle: np.ndarray,
        video_len: np.ndarray,
    ) -> List[StrokePrediction]:
        """Run inference on one or more prepared sequences."""
        jnb = torch.as_tensor(human_pose, dtype=torch.float32, device=self.device)
        shuttle_tensor = torch.as_tensor(shuttle, dtype=torch.float32, device=self.device)
        lengths = torch.as_tensor(
            np.asarray(video_len).reshape(-1), dtype=torch.long, device=self.device
        )

        if jnb.ndim != 4 or jnb.shape[-2:] != (2, 72):
            raise ValueError(f"Unexpected JnB shape: {tuple(jnb.shape)}")
        if shuttle_tensor.ndim != 3 or shuttle_tensor.shape[-1] != 2:
            raise ValueError(f"Unexpected shuttle shape: {tuple(shuttle_tensor.shape)}")

        logits = self.model(jnb, shuttle_tensor, lengths)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()

        predictions: List[StrokePrediction] = []
        for row in probabilities:
            predictions.append(self._prediction_from_probabilities(row))
        return predictions

    def _prediction_from_probabilities(self, row: np.ndarray) -> StrokePrediction:
        """Keep fine-class confidence distinct from summed category probability."""
        if len(row) != len(self.class_names):
            raise ValueError(
                f"Expected {len(self.class_names)} fine probabilities, got {len(row)}"
            )
        fine_index = int(np.argmax(row))
        fine_label = self.class_names[fine_index]
        category = fine_index_to_category(fine_index)
        category_probs = {name: 0.0 for name in self.categories}
        for index, probability in enumerate(row):
            category_probs[fine_index_to_category(index)] += float(probability)
        return StrokePrediction(
            category=category,
            fine_label=fine_label,
            fine_index=fine_index,
            confidence=float(row[fine_index]),
            category_confidence=float(category_probs[category]),
            probabilities=category_probs,
            fine_probabilities={
                self.class_display_names[index]: float(probability)
                for index, probability in enumerate(row)
            },
            source="bst",
        )

    @torch.no_grad()
    def predict(
        self,
        human_pose: np.ndarray,
        shuttle: np.ndarray,
        video_len: np.ndarray,
    ) -> StrokePrediction:
        return self.predict_batch(
            human_pose[None, ...] if human_pose.ndim == 3 else human_pose,
            shuttle[None, ...] if shuttle.ndim == 2 else shuttle,
            np.asarray(video_len).reshape(-1),
        )[0]
