from .Planner import planner
from .Policy import policy

MODEL_REPO = {
    'planner': planner,
    'policy': policy,
}

def create_model(model_name, **kwargs):
    """Factory function to create a model from the repository."""
    if model_name not in MODEL_REPO:
        raise ValueError(f"Unknown model: {model_name}")
    return MODEL_REPO[model_name](**kwargs)
