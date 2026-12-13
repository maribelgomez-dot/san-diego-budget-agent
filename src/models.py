"""The one Claude model this project may call.

Author: Andrew Massa (drafted with Claude's help).

The point of the project is that a small, cheap model with our search and
tools can be accurate, and our API key holds $10. So every Claude API call in
src/ goes through check_model, which refuses anything but Claude Haiku 5.5:
a request for Opus (or any other model) fails before it is sent, so it
costs nothing.
"""
HAIKU = "claude-haiku-5-5"
ALLOWED_MODELS = {HAIKU}


def check_model(model):
    """Raise before any API call that would use a model other than Haiku 5.5."""
    if model not in ALLOWED_MODELS:
        raise ValueError(f"{model!r} is not allowed: this project uses only {HAIKU} "
                         f"(small, cheap model; $10 API budget). See src/models.py.")
    return model
