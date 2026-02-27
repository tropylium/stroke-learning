from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .registry import get_stroke
from .stroke import Stroke, StrokeConfig, StrokeParams


class ChoiceConfig(StrokeConfig):
    """Configuration for choice stroke - selects between multiple stroke types."""
    
    name: Literal["choice"] = "choice"
    strokes: list[str]  # List of stroke names to choose from (e.g., ["circle", "rectangle"])
    
    def __init__(self, strokes: list[str], **kwargs):
        if len(strokes) < 2:
            raise ValueError("ChoiceConfig requires at least 2 stroke types")
        super().__init__(strokes=strokes, **kwargs)


@dataclass
class ChoiceParams(StrokeParams):
    """
    Parameters for a choice stroke - contains the choice value and the actual stroke params.
    """
    choice_value: float  # In [0, 1], determines which stroke to use
    stroke_name: str  # Which stroke was chosen
    stroke_params: StrokeParams  # The actual parameters for the chosen stroke
    
    def __str__(self) -> str:
        """Format choice stroke with its selected stroke."""
        return (
            f"ChoiceStroke(\n"
            f"  choice_value={self.choice_value:.2f} -> {self.stroke_name},\n"
            f"  params=\n{self.stroke_params}\n"
            f")"
        )


class Choice(Stroke[ChoiceConfig, ChoiceParams]):

    ConfigClass = ChoiceConfig
    ParamsClass = ChoiceParams

    def __init__(self, config: ChoiceConfig):
        super().__init__(config)
        # Load all stroke classes and get their param dimensions
        self.stroke_classes = [get_stroke(name) for name in config.strokes]
        self.strokes = [cls.default() for cls in self.stroke_classes]
        self.param_dims = [s.param_dim() for s in self.strokes]
        self.max_param_dim = max(self.param_dims)

    @override
    def param_dim(self) -> int:
        """1 (choice) + max(param_dim of all stroke types)."""
        return 1 + self.max_param_dim

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[ChoiceParams]:
        """Generate N choice strokes by randomly selecting stroke types."""
        choice_values = torch.rand(N, generator=rng)

        # Generate a full batch for every stroke type using their own distributions
        all_stroke_params = [stroke.generate(N, rng) for stroke in self.strokes]

        num_strokes = len(self.strokes)
        results = []
        for i in range(N):
            choice_val = choice_values[i].item()
            stroke_idx = min(int(choice_val * num_strokes), num_strokes - 1)
            results.append(ChoiceParams(
                choice_value=choice_val,
                stroke_name=self.config.strokes[stroke_idx],
                stroke_params=all_stroke_params[stroke_idx][i],
            ))

        return results

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: ChoiceParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        """Draw the chosen stroke."""
        # Get the stroke instance for the chosen type
        stroke_idx = self.config.strokes.index(param.stroke_name)
        chosen_stroke = self.strokes[stroke_idx]

        # Delegate drawing to the chosen stroke
        return chosen_stroke.draw(drawing, param.stroke_params, rng)

    @override
    def single_param_to_tensor(self, param: ChoiceParams) -> torch.Tensor:
        """Convert choice params to tensor with padding."""
        # Get the stroke for this param
        stroke_idx = self.config.strokes.index(param.stroke_name)
        chosen_stroke = self.strokes[stroke_idx]

        # Convert the stroke params to tensor
        stroke_tensor = chosen_stroke.params_to_tensor([param.stroke_params])[0]

        # Pad to max_param_dim if needed
        if len(stroke_tensor) < self.max_param_dim:
            padding = torch.zeros(self.max_param_dim - len(stroke_tensor))
            stroke_tensor = torch.cat([stroke_tensor, padding])

        # Prepend choice value
        full_tensor = torch.cat([torch.tensor([param.choice_value]), stroke_tensor])

        return full_tensor

    @override
    def single_tensor_to_param(self, tensor: torch.Tensor) -> ChoiceParams:
        """Convert tensor to choice params."""

        choice_val = tensor[0].item()

        # Determine which stroke to use
        num_strokes = len(self.strokes)
        stroke_idx = int(choice_val * num_strokes)
        if stroke_idx >= num_strokes:
            stroke_idx = num_strokes - 1

        chosen_stroke = self.strokes[stroke_idx]
        chosen_name = self.config.strokes[stroke_idx]
        chosen_param_dim = self.param_dims[stroke_idx]

        # Extract relevant params for the chosen stroke
        stroke_tensor = tensor[1 : 1 + chosen_param_dim]

        # Convert to stroke params
        stroke_params = chosen_stroke.single_tensor_to_param(stroke_tensor)

        return ChoiceParams(
            choice_value=choice_val,
            stroke_name=chosen_name,
            stroke_params=stroke_params,
        )
